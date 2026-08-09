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
    """
    Encodes a sensor window into a fixed-size feature vector via a
    1D-CNN downsampling stack followed by a bidirectional GRU and
    mean+max temporal pooling.
    """

    def __init__(
        self,
        in_channels: int = 9,
        conv_channels: tuple[int, ...] = (32, 64, 96),
        gru_hidden: int = 64,
        out_dim: int = 128,
        dropout: float = 0.1,
    ):
        """
        Build the encoder's layers.

        Parameters
        ----------
        in_channels : int, default 9
            Number of input sensor channels (the UCI HAR inertial signals:
            3 total_acc + 3 body_acc + 3 body_gyro).
        conv_channels : tuple[int, ...], default (32, 64, 96)
            Output channel count for each Conv1d layer in the downsampling
            stack. Each layer uses stride 2, so with the default 128-step
            input and 3 layers, the temporal dimension shrinks
            128 -> 64 -> 32 -> 16.
        gru_hidden : int, default 64
            Hidden size of the (single-layer, bidirectional) GRU that runs
            over the downsampled sequence.
        out_dim : int, default 128
            Dimensionality of the final output feature vector.
        dropout : float, default 0.1
            Dropout probability applied to the pooled features before the
            final linear projection.

        Returns
        -------
        None
        """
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
        """
        Encode a batch of sensor windows.

        Parameters
        ----------
        x : torch.Tensor
            Sensor windows, shape (B, 128, 9), float.

        Returns
        -------
        torch.Tensor
            Fixed-size feature vectors, shape (B, out_dim).
        """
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
    """
    sensor window -> encoder -> linear head. The engineering baseline
    this project compares the frozen-LLM context-embedding model against.
    """

    def __init__(self, encoder: SensorEncoder, num_classes: int = 6):
        """
        Parameters
        ----------
        encoder : SensorEncoder
            A (typically freshly-constructed) sensor encoder instance.
            This class does not modify or share it with anything else.
        num_classes : int, default 6
            Number of output activity classes.

        Returns
        -------
        None
        """
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Sensor windows, shape (B, 128, 9), float.

        Returns
        -------
        torch.Tensor
            Class logits, shape (B, num_classes).
        """
        feats = self.encoder(x)
        return self.head(feats)


class Projector(nn.Module):
    """
    Maps the sensor encoder's output to a single vector in the frozen
    LLM's embedding space -- i.e. one embedding-space "token" per sensor
    window, not a sequence of sensor tokens.
    """

    def __init__(self, in_dim: int, llm_hidden_dim: int):
        """
        Parameters
        ----------
        in_dim : int
            Dimensionality of the sensor encoder's output (its `out_dim`).
        llm_hidden_dim : int
            Target dimensionality, matching the frozen LLM's token
            embedding size (read from `llm.config.hidden_size` by the
            caller, not hardcoded).

        Returns
        -------
        None

        Notes
        -----
        The final linear layer's weights are initialized with a small
        std (0.02) and zero bias, so the projector starts out producing
        small-magnitude vectors similar in scale to the LLM's own token
        embeddings, rather than an arbitrarily large/small vector the
        frozen model has never encountered.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
        )
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Sensor encoder output, shape (B, in_dim).

        Returns
        -------
        torch.Tensor
            Projected context embeddings, shape (B, llm_hidden_dim).
        """
        return self.net(x)


def count_trainable_params(*modules: nn.Module) -> int:
    """
    Count trainable (requires_grad=True) parameters across one or more
    modules. Used to verify the project's <10M trainable-parameter budget
    for encoder + projector + head combined.

    Parameters
    ----------
    *modules : nn.Module
        One or more modules to count parameters over. Passing several
        modules that happen to share parameters would double-count those
        shared parameters; the modules used in this project don't share
        parameters with each other.

    Returns
    -------
    int
        Total number of trainable scalar parameters across all given
        modules.
    """
    return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)