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
    """
    A single data split (e.g. train, val, or test) held in memory.

    Attributes
    ----------
    X : np.ndarray
        Sensor windows, shape (N, 128, 9), float32. Channel order matches
        SIGNALS above.
    y : np.ndarray
        Activity labels, shape (N,), int64, 0-indexed (0-5, matching
        LABEL_NAMES) -- note the raw UCI files are 1-indexed; that offset
        is corrected when the split is loaded.
    subjects : np.ndarray
        Subject id per window, shape (N,), int64. Used to perform
        subject-wise (not row-wise) splitting so no person's windows are
        split across train and validation.
    """

    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray


def _load_signal_file(path: pathlib.Path) -> np.ndarray:
    """
    Load one UCI HAR inertial-signal text file.

    Parameters
    ----------
    path : pathlib.Path
        Path to a single-channel file such as
        `train/Inertial Signals/total_acc_x_train.txt`, where each row is
        one window's 128 whitespace-separated float readings.

    Returns
    -------
    np.ndarray
        Array of shape (N, 128), float32, where N is the number of
        windows in this file.
    """
    return np.loadtxt(path, dtype=np.float32)


def _load_split(root: pathlib.Path, split: str) -> HARSplit:
    """
    Load one full split ("train" or "test"): all 9 inertial-signal
    channels stacked together, plus labels and subject ids.

    Parameters
    ----------
    root : pathlib.Path
        Path to the extracted UCI HAR dataset root (the directory that
        directly contains `train/` and `test/`).
    split : str
        Either "train" or "test" -- selects which subdirectory and file
        suffix to read.

    Returns
    -------
    HARSplit
        X of shape (N, 128, 9), y of shape (N,) (0-indexed), subjects of
        shape (N,).

    Raises
    ------
    FileNotFoundError
        If any of the 9 expected inertial-signal files is missing (with a
        message pointing at scripts/download_data.py).
    AssertionError
        If the row counts of X/y/subjects disagree, or if a window's
        shape isn't exactly (128, 9).
    """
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
    """
    Load the official UCI HAR train and test splits, as shipped.

    Parameters
    ----------
    root : str | pathlib.Path
        Path to the extracted UCI HAR dataset root (typically
        "data/UCI_HAR_Dataset", produced by scripts/download_data.py).

    Returns
    -------
    tuple[HARSplit, HARSplit]
        (train, test). `train` still contains all official training
        subjects at this point -- use make_train_val_split() to carve a
        validation set out of it. `test` is the official test split and
        should never be touched for model selection.
    """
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

    Parameters
    ----------
    train : HARSplit
        The full official training split, as returned by load_train_test().
    val_fraction : float, default 0.2
        Approximate fraction of *subjects* (not rows) to hold out for
        validation. The actual number of subjects held out is
        `max(1, round(n_subjects * val_fraction))`.
    seed : int, default 42
        Seed for the subject shuffle, so the split is reproducible.

    Returns
    -------
    tuple[HARSplit, HARSplit]
        (fit_split, val_split): fit_split contains the remaining training
        subjects to actually train on; val_split contains the held-out
        subjects. Their subject id sets are guaranteed disjoint (checked
        with an assertion).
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
    """
    Compute per-channel mean and standard deviation for z-score
    normalization, using only the given split (intended to be called on
    the *fit* training split, never on val or test, to avoid leakage).

    Parameters
    ----------
    train : HARSplit
        The split to compute statistics from (typically `fit_split` from
        make_train_val_split()).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (mean, std), each of shape (9,), float32 -- one value per sensor
        channel. Any channel with near-zero std (< 1e-6) has its std
        clamped to 1.0 to avoid dividing by ~0.
    """
    mean = train.X.reshape(-1, train.X.shape[-1]).mean(axis=0)
    std = train.X.reshape(-1, train.X.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_normalization(
    split: HARSplit, mean: np.ndarray, std: np.ndarray
) -> HARSplit:
    """
    Apply z-score normalization ((X - mean) / std) to a split's sensor
    windows, using externally-supplied statistics (so the same stats,
    computed once on the fit split, can be applied consistently to fit,
    val, and test).

    Parameters
    ----------
    split : HARSplit
        The split to normalize. y and subjects are passed through
        unchanged.
    mean : np.ndarray
        Per-channel mean, shape (9,), as returned by
        compute_normalization_stats().
    std : np.ndarray
        Per-channel standard deviation, shape (9,), as returned by
        compute_normalization_stats().

    Returns
    -------
    HARSplit
        A new HARSplit with X normalized (float32), y and subjects
        unchanged from the input.
    """
    X = (split.X - mean) / std
    return HARSplit(X=X.astype(np.float32), y=split.y, subjects=split.subjects)