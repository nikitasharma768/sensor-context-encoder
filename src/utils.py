"""
Shared utilities: reproducibility seeding, a torch Dataset wrapper around
HARSplit, and accuracy metrics used by all training/eval scripts.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import HARSplit


def set_seed(seed: int = 42):
    """
    Seed Python's `random`, NumPy, and PyTorch (CPU and all CUDA devices)
    for reproducibility.

    Parameters
    ----------
    seed : int, default 42
        The seed value to apply across all three RNGs.

    Returns
    -------
    None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class HARTorchDataset(Dataset):
    """
    Thin torch.utils.data.Dataset wrapper around a HARSplit, converting
    its NumPy arrays to torch tensors once at construction time.
    """

    def __init__(self, split: HARSplit):
        """
        Parameters
        ----------
        split : HARSplit
            The data split to wrap (typically already normalized via
            src.data.apply_normalization).

        Returns
        -------
        None
        """
        self.X = torch.from_numpy(split.X).float()
        self.y = torch.from_numpy(split.y).long()

    def __len__(self):
        """
        Returns
        -------
        int
            Number of windows in this dataset.
        """
        return len(self.y)

    def __getitem__(self, idx):
        """
        Parameters
        ----------
        idx : int
            Index of the window to retrieve.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            (x, y): x of shape (128, 9) float, y a scalar long tensor
            (the 0-indexed class label).
        """
        return self.X[idx], self.y[idx]


@torch.no_grad()
def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    """
    Compute overall classification accuracy.

    Parameters
    ----------
    logits : torch.Tensor
        Model output logits, shape (N, num_classes).
    y : torch.Tensor
        Ground-truth labels, shape (N,), matching logits' first
        dimension.

    Returns
    -------
    float
        Fraction of examples where argmax(logits) == y, in [0, 1].
    """
    preds = logits.argmax(dim=-1)
    return (preds == y).float().mean().item()


@torch.no_grad()
def per_class_accuracy(logits: torch.Tensor, y: torch.Tensor, num_classes: int = 6):
    """
    Compute accuracy separately for each class.

    Parameters
    ----------
    logits : torch.Tensor
        Model output logits, shape (N, num_classes).
    y : torch.Tensor
        Ground-truth labels, shape (N,).
    num_classes : int, default 6
        Number of classes to report on (class indices 0..num_classes-1).

    Returns
    -------
    dict[int, float]
        Maps each class index to its accuracy (fraction of that class's
        examples correctly predicted). A class with zero examples in `y`
        maps to float('nan') rather than raising an error.
    """
    preds = logits.argmax(dim=-1)
    out = {}
    for c in range(num_classes):
        mask = y == c
        if mask.sum() == 0:
            out[c] = float("nan")
        else:
            out[c] = (preds[mask] == c).float().mean().item()
    return out