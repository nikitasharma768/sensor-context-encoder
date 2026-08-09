from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import HARSplit


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class HARTorchDataset(Dataset):
    def __init__(self, split: HARSplit):
        self.X = torch.from_numpy(split.X).float()
        self.y = torch.from_numpy(split.y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


@torch.no_grad()
def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == y).float().mean().item()


@torch.no_grad()
def per_class_accuracy(logits: torch.Tensor, y: torch.Tensor, num_classes: int = 6):
    preds = logits.argmax(dim=-1)
    out = {}
    for c in range(num_classes):
        mask = y == c
        if mask.sum() == 0:
            out[c] = float("nan")
        else:
            out[c] = (preds[mask] == c).float().mean().item()
    return out
