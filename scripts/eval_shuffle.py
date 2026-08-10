"""
Sensor-dependence check.

Takes the *already-trained* context-embedding model, computes projected
context embeddings for the entire test set, then shuffles those whole
embeddings *globally across the whole test set* (not individual values
within an embedding, and not just within a mini-batch) before splicing
them into the frozen LLM. No parameters are touched or retrained.

Why a global shuffle and not a per-batch shuffle: UCI HAR's test rows
are not i.i.d.-shuffled on disk -- they sit in contiguous blocks by
subject and by activity (since each block of windows comes from one
continuous recording of one activity by one subject). A per-batch
shuffle can end up swapping an embedding with another window from the
*same* activity sitting nearby in the same batch, which understates the
true effect of breaking the sensor<->label correspondence. Shuffling
across the full test set (with a derangement, so no example is ever
paired with itself) avoids that.

If test accuracy under shuffling is close to the un-shuffled test
accuracy, the classification head is not actually relying on the
sensor-conditioned content of the embedding -- e.g. it could be reading
some fixed statistic of the LLM's output that doesn't depend on which
window produced the embedding. A meaningful drop is evidence that the
model is really using the matching sensor input.

Usage:
    python scripts/eval_shuffle.py --checkpoint results/context_model.pt \
        --data-root data/UCI_HAR_Dataset --n-shuffles 5
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.data import load_train_test, apply_normalization, LABEL_NAMES
from src.encoder import SensorEncoder, Projector
from src.context_model import ContextEmbeddingModel
from src.utils import set_seed, HARTorchDataset, accuracy

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"


def parse_args():
    """
    Define and parse command-line arguments for the shuffle check.

    Parameters
    ----------
    None (reads from sys.argv)

    Returns
    -------
    argparse.Namespace
        Parsed arguments: checkpoint (path to a context_model.pt produced
        by train_context.py), data_root, batch_size (used only for
        chunking the LLM forward passes, not for shuffling), n_shuffles
        (number of independent global permutations to average over),
        seed, out (json output path), device.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="results/context_model.pt")
    p.add_argument("--data-root", type=str, default="data/UCI_HAR_Dataset")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-shuffles", type=int, default=5, help="repeat with different random global permutations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="results/shuffle_check.json")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def compute_all_context_embeddings(model, loader, device):
    """
    Run the encoder + projector over an entire dataloader once and
    collect every projected context embedding and label, in the loader's
    iteration order. Computed once and reused across the normal
    evaluation and every shuffle trial, so the (frozen, deterministic)
    encoder doesn't need to be re-run repeatedly.

    Parameters
    ----------
    model : ContextEmbeddingModel
        The trained model; only its `.encoder` and `.projector` are used
        here.
    loader : torch.utils.data.DataLoader
        Yields (x, y) batches, x of shape (B, 128, 9), y of shape (B,).
        Should NOT use shuffle=True, so that embeddings/labels stay in a
        consistent, reproducible order across calls.
    device : str | torch.device
        Device to run the encoder/projector on.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        (context_embeds, labels): context_embeds of shape (N, D) on CPU,
        labels of shape (N,) on CPU, both in the loader's iteration
        order (N = total number of examples in the loader).
    """
    model.eval()
    all_embeds, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            feats = model.encoder(x)
            ctx = model.projector(feats)
            all_embeds.append(ctx.cpu())
            all_y.append(y)
    return torch.cat(all_embeds), torch.cat(all_y)


def global_derangement(n: int, generator: torch.Generator) -> torch.Tensor:
    """
    Produce a random permutation of range(n) with no fixed points (a
    derangement), so that every one of the n examples is guaranteed to
    be paired with a *different* example's embedding -- never its own --
    when running the sensor-dependence check globally across an entire
    test set.

    Parameters
    ----------
    n : int
        Number of elements to permute (the size of the test set).
    generator : torch.Generator
        Source of randomness, so repeated calls with different seeds
        yield independent, reproducible permutations.

    Returns
    -------
    torch.Tensor
        A LongTensor permutation of [0, n) such that perm[i] != i for
        every i, whenever that's possible (n > 1). For n <= 1 a true
        derangement doesn't exist, so the (unavoidably fixed) identity
        permutation is returned instead.
    """
    if n <= 1:
        return torch.arange(n)
    perm = torch.randperm(n, generator=generator)
    positions = torch.arange(n)
    fixed = perm == positions
    while fixed.any():
        idx = fixed.nonzero(as_tuple=True)[0]
        if len(idx) == 1:
            # Single leftover fixed point: swap it with its neighbor.
            j = (idx[0].item() + 1) % n
            perm[idx[0]], perm[j] = perm[j].clone(), perm[idx[0]].clone()
        else:
            # Rotate all fixed-point slots among themselves by one --
            # this can only reintroduce a fixed point if len(idx) == 1,
            # which is handled above, so this loop always terminates.
            perm[idx] = torch.roll(perm[idx], shifts=1)
        fixed = perm == positions
    return perm


def run_in_batches(model, context_embeds, batch_size, device):
    """
    Feed a (possibly shuffled) set of pre-computed context embeddings
    through the frozen-LLM splice + classification head, in chunks, to
    bound memory usage.

    Parameters
    ----------
    model : ContextEmbeddingModel
        The trained model; uses `.forward_from_context_embed()`.
    context_embeds : torch.Tensor
        Context embeddings to classify, shape (N, D), on CPU.
    batch_size : int
        Number of examples to run through the LLM at a time.
    device : str | torch.device
        Device to move each chunk to before the forward pass.

    Returns
    -------
    torch.Tensor
        Class logits for all N examples, shape (N, num_classes), on
        `device`.
    """
    model.eval()
    all_logits = []
    with torch.no_grad():
        for i in range(0, context_embeds.shape[0], batch_size):
            chunk = context_embeds[i : i + batch_size].to(device)
            all_logits.append(model.forward_from_context_embed(chunk))
    return torch.cat(all_logits)


def main():
    """
    End-to-end entry point for the sensor-dependence check: load a
    trained context-model checkpoint, rebuild the (frozen LLM + trained
    encoder/projector/head) model around it, compute every test
    example's context embedding once, evaluate normally and under
    several independent global derangements of those embeddings, and
    report/save the comparison.

    Parameters
    ----------
    None (reads configuration from parse_args() / command line)

    Returns
    -------
    None
        Side effects: prints a JSON summary to stdout and writes it to
        `--out`. The summary includes normal_test_acc, the list of
        shuffled_test_accs across --n-shuffles independent global
        derangements, their mean/std, the accuracy_drop (normal -
        shuffled mean), and chance_level (1 / num_classes) for reference.
    """
    args = parse_args()
    set_seed(args.seed)
    device = args.device

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mean, std = ckpt["mean"], ckpt["std"]

    _, test = load_train_test(args.data_root)
    test = apply_normalization(test, mean, std)
    # No shuffle=True here: we want a fixed, reproducible iteration order
    # so context_embeds[i] and labels[i] line up consistently across the
    # normal-eval pass and every shuffled pass below.
    test_loader = DataLoader(HARTorchDataset(test), batch_size=args.batch_size, shuffle=False)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Match train_context.py: force float32 to avoid a dtype mismatch
    # between our spliced float32 embeddings and a bfloat16-loaded model.
    llm = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    encoder = SensorEncoder()
    projector = Projector(in_dim=encoder.out_dim, llm_hidden_dim=llm.config.hidden_size)
    model = ContextEmbeddingModel(
        encoder, projector, llm, tokenizer, num_classes=len(LABEL_NAMES), device=device
    ).to(device)
    model.encoder.load_state_dict(ckpt["encoder"])
    model.projector.load_state_dict(ckpt["projector"])
    model.head.load_state_dict(ckpt["head"])

    print("Computing context embeddings for the full test set...")
    context_embeds, y = compute_all_context_embeddings(model, test_loader, device)
    y = y.to(device)
    n = context_embeds.shape[0]
    print(f"Test set size: {n}")

    normal_logits = run_in_batches(model, context_embeds, args.batch_size, device)
    normal_acc = accuracy(normal_logits, y)

    shuffled_accs = []
    for i in range(args.n_shuffles):
        g = torch.Generator().manual_seed(args.seed + i)
        perm = global_derangement(n, g)
        shuffled_embeds = context_embeds[perm]
        shuf_logits = run_in_batches(model, shuffled_embeds, args.batch_size, device)
        shuffled_accs.append(accuracy(shuf_logits, y))
        print(f"shuffle {i+1}/{args.n_shuffles}  acc={shuffled_accs[-1]:.4f}")

    results = {
        "test_set_size": n,
        "normal_test_acc": normal_acc,
        "shuffled_test_accs": shuffled_accs,
        "shuffled_test_acc_mean": float(np.mean(shuffled_accs)),
        "shuffled_test_acc_std": float(np.std(shuffled_accs)),
        "accuracy_drop": normal_acc - float(np.mean(shuffled_accs)),
        "chance_level": 1.0 / len(LABEL_NAMES),
    }
    print(json.dumps(results, indent=2))

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()