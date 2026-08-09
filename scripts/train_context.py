"""
Train the context-embedding model:

    sensor window -> sensor encoder -> projector -> frozen LLM -> linear head

Only the encoder, projector, and head are trained. All SmolLM2-360M-Instruct
parameters, including its token-embedding table, are frozen.

Usage:
    python scripts/train_context.py --data-root data/UCI_HAR_Dataset --epochs 15

Requires network access to huggingface.co to download the model/tokenizer
the first time this is run (not available inside the build sandbox --
run this on your own machine / Colab / CI).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.data import (
    load_train_test,
    make_train_val_split,
    compute_normalization_stats,
    apply_normalization,
    LABEL_NAMES,
)
from src.encoder import SensorEncoder, Projector, count_trainable_params
from src.context_model import ContextEmbeddingModel
from src.utils import set_seed, HARTorchDataset, accuracy, per_class_accuracy

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"


def parse_args():
    """
    Define and parse command-line arguments for this training script.

    Parameters
    ----------
    None (reads from sys.argv)

    Returns
    -------
    argparse.Namespace
        Parsed arguments: data_root, epochs, batch_size, lr, val_fraction,
        seed, out (checkpoint path), metrics_out (json path), device.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default="data/UCI_HAR_Dataset")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="results/context_model.pt")
    p.add_argument("--metrics-out", type=str, default="results/context_model_metrics.json")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def evaluate(model, loader, device):
    """
    Run the model over an entire dataloader in eval mode and compute
    overall + per-class accuracy.

    Parameters
    ----------
    model : ContextEmbeddingModel
        The model to evaluate. Its .eval() is called internally (which,
        via ContextEmbeddingModel.train(), also keeps the frozen LLM in
        eval mode).
    loader : torch.utils.data.DataLoader
        Yields (x, y) batches, x of shape (B, 128, 9), y of shape (B,).
    device : str | torch.device
        Device to move each batch to before the forward pass.

    Returns
    -------
    tuple[float, dict[int, float]]
        (overall_accuracy, per_class_accuracy) where per_class_accuracy
        maps class index (0-5) to that class's accuracy (float('nan') if
        the class had zero examples in this loader).
    """
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            all_logits.append(logits)
            all_y.append(y)
    all_logits = torch.cat(all_logits)
    all_y = torch.cat(all_y)
    return accuracy(all_logits, all_y), per_class_accuracy(all_logits, all_y)


def main():
    """
    End-to-end training entry point: load data, load and freeze the LLM,
    build the trainable encoder/projector/head, train for the requested
    number of epochs while tracking the best validation accuracy, then
    evaluate the best checkpoint on the test set and save both the
    checkpoint (encoder/projector/head state dicts + normalization stats)
    and a metrics JSON file.

    Parameters
    ----------
    None (reads configuration from parse_args() / command line)

    Returns
    -------
    None
        Side effects: writes a checkpoint to `--out` and a metrics JSON
        file to `--metrics-out`, and prints per-epoch progress plus final
        val/test accuracy to stdout.
    """
    args = parse_args()
    set_seed(args.seed)
    device = args.device

    train_full, test = load_train_test(args.data_root)
    fit_split, val_split = make_train_val_split(train_full, args.val_fraction, args.seed)
    mean, std = compute_normalization_stats(fit_split)
    fit_split = apply_normalization(fit_split, mean, std)
    val_split = apply_normalization(val_split, mean, std)
    test = apply_normalization(test, mean, std)

    train_loader = DataLoader(HARTorchDataset(fit_split), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(HARTorchDataset(val_split), batch_size=args.batch_size)
    test_loader = DataLoader(HARTorchDataset(test), batch_size=args.batch_size)

    print(f"Loading frozen LLM: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Force float32: the trainable encoder/projector/head run in float32,
    # and some transformers versions default to loading this checkpoint
    # in bfloat16, which mismatches when we splice our embeddings in via
    # inputs_embeds. float32 also keeps CPU training numerically simple.
    llm = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    encoder = SensorEncoder()
    projector = Projector(in_dim=encoder.out_dim, llm_hidden_dim=llm.config.hidden_size)
    model = ContextEmbeddingModel(
        encoder, projector, llm, tokenizer, num_classes=len(LABEL_NAMES), device=device
    ).to(device)

    n_params = count_trainable_params(model.encoder, model.projector, model.head)
    print(f"Trainable params (encoder+projector+head): {n_params:,}")
    n_frozen = sum(p.numel() for p in model.llm.parameters())
    print(f"Frozen LLM params: {n_frozen:,}")

    trainable_params = (
        list(model.encoder.parameters())
        + list(model.projector.parameters())
        + list(model.head.parameters())
    )
    opt = torch.optim.AdamW(trainable_params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)
        sched.step()

        val_acc, _ = evaluate(model, val_loader, device)
        print(f"epoch {epoch+1:3d}/{args.epochs}  train_loss={total_loss/len(fit_split.y):.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {
                "encoder": {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()},
                "projector": {k: v.detach().cpu().clone() for k, v in model.projector.state_dict().items()},
                "head": {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()},
            }

    model.encoder.load_state_dict(best_state["encoder"])
    model.projector.load_state_dict(best_state["projector"])
    model.head.load_state_dict(best_state["head"])

    test_acc, test_per_class = evaluate(model, test_loader, device)
    print(f"\nBest val_acc={best_val_acc:.4f}  Final test_acc={test_acc:.4f}")

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {**best_state, "mean": mean, "std": std, "trainable_params": n_params},
        args.out,
    )

    metrics = {
        "trainable_params": n_params,
        "frozen_llm_params": n_frozen,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_per_class_acc": {LABEL_NAMES[c]: a for c, a in test_per_class.items()},
    }
    with open(args.metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved checkpoint to {args.out} and metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()