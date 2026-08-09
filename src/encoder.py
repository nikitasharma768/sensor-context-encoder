"""
Shared sensor encoder: window (B, 128, 9) -> fixed-size embedding (B, D).

Architecture: a small 1D-CNN stack (channel-mixing + temporal downsampling)
followed by a BiGRU over the downsampled sequence and mean+max pooling.
The CNN gives cheap local feature extraction across the 9 channels; the
BiGRU gives the model a way to use ordering/dynamics beyond a fixed
receptive field, which matters for telling e.g. walking from
walking_upstairs. Everything is deliberately small: the whole point of the
challenge is to see whether a compact encoder's output is usable by a
frozen LLM, not to build the best possible HAR model.

This module is used, unmodified, by both:
  - the direct classifier (encoder -> linear head)
  - the context-embedding model (encoder -> projector -> frozen LLM -> head)
so that any accuracy difference between the two reflects the LLM path,
not a different feature extractor.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SensorEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 9,
        conv_channels: tuple[int, ...] = (32, 64, 96),
        gru_hidden: int = 64,
        out_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        conv_layers = []
        c_in = in_channels
        for c_out in conv_channels:
            conv_layers += [
                nn.Conv1d(c_in, c_out, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(c_out),
                nn.GELU(),
            ]
            c_in = c_out
        self.conv = nn.Sequential(*conv_layers)  # (B, C, 128) -> (B, C_last, 16)

        self.gru = nn.GRU(
            input_size=conv_channels[-1],
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(gru_hidden * 2 * 2, out_dim)  # *2 bidir, *2 mean+max pool
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 128, 9) -> conv wants (B, 9, 128)
        x = x.transpose(1, 2)
        x = self.conv(x)  # (B, C, T')
        x = x.transpose(1, 2)  # (B, T', C)
        seq, _ = self.gru(x)  # (B, T', 2*gru_hidden)
        mean_pool = seq.mean(dim=1)
        max_pool, _ = seq.max(dim=1)
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        pooled = self.dropout(pooled)
        return self.out(pooled)  # (B, out_dim)


class DirectClassifier(nn.Module):
    """sensor window -> encoder -> linear head. The engineering baseline."""

    def __init__(self, encoder: SensorEncoder, num_classes: int = 6):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        return self.head(feats)


class Projector(nn.Module):
    """encoder output -> one token in the frozen LLM's embedding space."""

    def __init__(self, in_dim: int, llm_hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
        )
        # Keep the initial scale close to the LLM's own embedding scale so
        # training starts from a sane point rather than a huge/tiny vector
        # the frozen model has never seen.
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_trainable_params(*modules: nn.Module) -> int:
    return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)
