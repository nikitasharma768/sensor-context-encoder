"""
Data loading for the UCI HAR "Inertial Signals" windows.

Dataset layout expected (after download_data.py has run):

  data/UCI_HAR_Dataset/
    train/
      Inertial Signals/
        total_acc_x_train.txt ... body_gyro_z_train.txt   (9 files)
      subject_train.txt
      y_train.txt
    test/
      Inertial Signals/
        total_acc_x_test.txt ... body_gyro_z_test.txt
      subject_test.txt
      y_test.txt

Each *_{train,test}.txt inertial signal file has one row per window and
128 whitespace-separated float columns (one row per 128-timestep window).
y_{train,test}.txt has one integer label (1-6) per row.
subject_{train,test}.txt has one integer subject id per row.

We stack the 9 signals along the last axis to get windows of shape (128, 9).
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

# Canonical channel order -- this order is fixed for the whole project.
# Change it and every saved checkpoint/embedding becomes invalid.
SIGNALS = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]

# UCI HAR labels are 1-indexed in the raw files.
LABEL_NAMES = [
    "walking",
    "walking_upstairs",
    "walking_downstairs",
    "sitting",
    "standing",
    "laying",
]


@dataclass
class HARSplit:
    X: np.ndarray  # (N, 128, 9) float32
    y: np.ndarray  # (N,) int64, 0-indexed
    subjects: np.ndarray  # (N,) int64


def _load_signal_file(path: pathlib.Path) -> np.ndarray:
    # np.loadtxt handles the fixed-width whitespace-separated format.
    return np.loadtxt(path, dtype=np.float32)


def _load_split(root: pathlib.Path, split: str) -> HARSplit:
    split_dir = root / split
    sig_dir = split_dir / "Inertial Signals"

    channels = []
    for name in SIGNALS:
        f = sig_dir / f"{name}_{split}.txt"
        if not f.exists():
            raise FileNotFoundError(
                f"Missing inertial signal file: {f}\n"
                "Run scripts/download_data.py first."
            )
        channels.append(_load_signal_file(f))  # each (N, 128)

    X = np.stack(channels, axis=-1)  # (N, 128, 9)

    y_raw = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64)
    y = y_raw - 1  # 0-index

    subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=np.int64)

    assert X.shape[0] == y.shape[0] == subjects.shape[0], "row count mismatch"
    assert X.shape[1:] == (128, 9), f"unexpected window shape {X.shape[1:]}"

    return HARSplit(X=X, y=y, subjects=subjects)


def load_train_test(root: str | pathlib.Path) -> tuple[HARSplit, HARSplit]:
    root = pathlib.Path(root)
    train = _load_split(root, "train")
    test = _load_split(root, "test")
    return train, test


def make_train_val_split(
    train: HARSplit, val_fraction: float = 0.2, seed: int = 42
) -> tuple[HARSplit, HARSplit]:
    """
    Carve a validation set out of the *training* subjects only, so no
    test-set information (rows or subjects) ever leaks into model
    selection. Splitting is done by subject id, not by row, so that all
    windows from a given person stay on one side.
    """
    rng = np.random.default_rng(seed)
    subject_ids = np.unique(train.subjects)
    rng.shuffle(subject_ids)

    n_val_subjects = max(1, int(round(len(subject_ids) * val_fraction)))
    val_subjects = set(subject_ids[:n_val_subjects].tolist())

    val_mask = np.isin(train.subjects, list(val_subjects))
    fit_mask = ~val_mask

    fit_split = HARSplit(
        X=train.X[fit_mask], y=train.y[fit_mask], subjects=train.subjects[fit_mask]
    )
    val_split = HARSplit(
        X=train.X[val_mask], y=train.y[val_mask], subjects=train.subjects[val_mask]
    )

    assert set(fit_split.subjects.tolist()).isdisjoint(set(val_split.subjects.tolist()))
    return fit_split, val_split


def compute_normalization_stats(train: HARSplit) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std computed on the *fit* training split only."""
    mean = train.X.reshape(-1, train.X.shape[-1]).mean(axis=0)
    std = train.X.reshape(-1, train.X.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_normalization(
    split: HARSplit, mean: np.ndarray, std: np.ndarray
) -> HARSplit:
    X = (split.X - mean) / std
    return HARSplit(X=X.astype(np.float32), y=split.y, subjects=split.subjects)
