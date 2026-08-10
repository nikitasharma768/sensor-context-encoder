"""
Sensor-dependence check.

Takes the *already-trained* context-embedding model, computes projected
context embeddings for the test set as usual, then shuffles those whole
embeddings across examples (not individual values within an embedding)
before splicing them into the frozen LLM. No parameters are touched or
retrained.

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
        by train_context.py), data_root, batch_size, n_shuffles (number of
        independent random permutations to average over), seed, out (json
        output path), device.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="results/context_model.pt")
    p.add_argument("--data-root", type=str, default="data/UCI_HAR_Dataset")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-shuffles", type=int, default=5, help="repeat with different random permutations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="results/shuffle_check.json")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def evaluate_normal(model, loader, device):
    """
    Run the model's ordinary forward() over an entire dataloader (no
    shuffling) and collect all logits/labels for later accuracy
    computation.

    Parameters
    ----------
    model : ContextEmbeddingModel
        The trained model, already loaded with its best checkpoint.
    loader : torch.utils.data.DataLoader
        Yields (x, y) batches, x of shape (B, 128, 9), y of shape (B,).
    device : str | torch.device
        Device to move each batch to before the forward pass.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        (all_logits, all_labels) concatenated across the whole loader,
        shapes (N, num_classes) and (N,) respectively.
    """
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            all_logits.append(model(x))
            all_y.append(y)
    return torch.cat(all_logits), torch.cat(all_y)


def evaluate_shuffled(model, loader, device, seed):
    """
    Run the model with its projected context embeddings shuffled within
    each batch, using model.forward_with_shuffled_context(). Shuffling is
    done per-batch (not globally across the whole test set) to keep the
    implementation simple and memory bounded; a permutation with no fixed
    points is used whenever batch size > 1, so every example's embedding
    is guaranteed to be swapped with a different example's.

    Parameters
    ----------
    model : ContextEmbeddingModel
        The trained model, already loaded with its best checkpoint.
    loader : torch.utils.data.DataLoader
        Yields (x, y) batches, x of shape (B, 128, 9), y of shape (B,).
    device : str | torch.device
        Device to move each batch (and the generated permutation) to.
    seed : int
        Seed for the per-call torch.Generator controlling the random
        permutations, so repeated calls with different seeds give
        independent shuffles.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        (all_logits, all_labels) concatenated across the whole loader,
        computed from the shuffled embeddings. Shapes (N, num_classes)
        and (N,).
    """
    model.eval()
    g = torch.Generator().manual_seed(seed)
    all_logits, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            B = x.shape[0]
            perm = torch.randperm(B, generator=g)
            # Ensure no fixed points when B > 1 (derangement-ish: rotate
            # by 1 if randperm happens to fix a point).
            if B > 1:
                fixed = (perm == torch.arange(B))
                if fixed.any():
                    perm = torch.roll(perm, shifts=1)
            logits = model.forward_with_shuffled_context(x, perm.to(device))
            all_logits.append(logits)
            all_y.append(y)
    return torch.cat(all_logits), torch.cat(all_y)


def main():
    """
    End-to-end entry point for the sensor-dependence check: load a
    trained context-model checkpoint, rebuild the (frozen LLM + trained
    encoder/projector/head) model around it, evaluate normally and under
    several independent embedding shuffles, and report/save the
    comparison.

    Parameters
    ----------
    None (reads configuration from parse_args() / command line)

    Returns
    -------
    None
        Side effects: prints a JSON summary to stdout and writes it to
        `--out`. The summary includes normal_test_acc, the list of
        shuffled_test_accs across --n-shuffles runs, their mean/std,
        the accuracy_drop (normal - shuffled mean), and chance_level
        (1 / num_classes) for reference.
    """
    args = parse_args()
    set_seed(args.seed)
    device = args.device

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mean, std = ckpt["mean"], ckpt["std"]

    _, test = load_train_test(args.data_root)
    test = apply_normalization(test, mean, std)
    test_loader = DataLoader(HARTorchDataset(test), batch_size=args.batch_size)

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

    normal_logits, y = evaluate_normal(model, test_loader, device)
    normal_acc = accuracy(normal_logits, y)

    shuffled_accs = []
    for i in range(args.n_shuffles):
        shuf_logits, y2 = evaluate_shuffled(model, test_loader, device, seed=args.seed + i)
        shuffled_accs.append(accuracy(shuf_logits, y2))

    results = {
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