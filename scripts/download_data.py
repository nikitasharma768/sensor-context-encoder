"""
Download and unpack the UCI HAR Using Smartphones dataset.

Run this from an environment that has internet access to archive.ics.uci.edu
(this sandbox's egress is restricted, so it must be run on your own machine
or CI):

    python scripts/download_data.py

It downloads the official zip, extracts it to data/UCI_HAR_Dataset/, and
verifies that the nine Inertial Signals files exist in both train and test.
"""

from __future__ import annotations

import pathlib
import shutil
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
ZIP_PATH = DATA_DIR / "har_smartphones.zip"
EXTRACT_DIR = DATA_DIR / "UCI_HAR_Dataset"

REQUIRED_FILES = [
    "train/Inertial Signals/{}_train.txt",
    "test/Inertial Signals/{}_test.txt",
]
SIGNALS = [
    "total_acc_x", "total_acc_y", "total_acc_z",
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
]


def download():
    """
    Download the official UCI HAR zip to data/har_smartphones.zip, unless
    it's already present.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Side effects: creates DATA_DIR if missing, downloads the zip via
        urllib, and prints progress/status messages.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        print(f"Zip already present at {ZIP_PATH}, skipping download.")
        return
    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, ZIP_PATH)
    print(f"Saved to {ZIP_PATH}")


def extract():
    """
    Extract the downloaded zip into data/UCI_HAR_Dataset/, unless it's
    already extracted. Handles the official archive's structure, where a
    second zip ("UCI HAR Dataset.zip") is nested inside the outer one.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Side effects: extracts to a temporary directory, locates the
        actual `train/`-containing directory (handling the nested-zip
        case), moves it to EXTRACT_DIR, and removes the temporary
        directory. Prints a status message.

    Raises
    ------
    RuntimeError
        If a `train/` directory can't be located anywhere in the
        extracted contents (i.e. the archive's structure doesn't match
        what this function expects).
    """
    if EXTRACT_DIR.exists() and any(EXTRACT_DIR.rglob("*_train.txt")):
        print(f"Already extracted at {EXTRACT_DIR}, skipping.")
        return

    tmp_dir = DATA_DIR / "_extract_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir()

    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(tmp_dir)

    # The official zip nests a second zip ("UCI HAR Dataset.zip") inside it.
    inner_zip = next(tmp_dir.rglob("UCI HAR Dataset.zip"), None)
    if inner_zip is not None:
        with zipfile.ZipFile(inner_zip) as zf:
            zf.extractall(tmp_dir)

    inner_dir = next(tmp_dir.rglob("train"), None)
    if inner_dir is None:
        raise RuntimeError("Could not locate 'train' directory after extraction.")
    src_root = inner_dir.parent

    if EXTRACT_DIR.exists():
        shutil.rmtree(EXTRACT_DIR)
    shutil.move(str(src_root), str(EXTRACT_DIR))
    shutil.rmtree(tmp_dir)
    print(f"Extracted to {EXTRACT_DIR}")


def verify():
    """
    Confirm that all 18 expected inertial-signal files (9 channels x
    {train, test}) exist under EXTRACT_DIR.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Prints a confirmation message on success.

    Raises
    ------
    RuntimeError
        If any expected file is missing, listing every missing path.
    """
    missing = []
    for split in ["train", "test"]:
        for sig in SIGNALS:
            p = EXTRACT_DIR / split / "Inertial Signals" / f"{sig}_{split}.txt"
            if not p.exists():
                missing.append(str(p))
    if missing:
        raise RuntimeError("Missing expected files:\n" + "\n".join(missing))
    print("All 18 inertial signal files (9 train + 9 test) verified present.")


if __name__ == "__main__":
    download()
    extract()
    verify()