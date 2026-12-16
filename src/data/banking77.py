"""Load Banking77's official train/test split.

The CSVs are not committed (see .gitignore). Download them with::

    python -m src.data.banking77 --download data/banking77

Source: PolyAI's task-specific-datasets repository (CC BY 4.0).
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from src.models.intents import BANKING77_INTENTS

BASE_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
)
EXPECTED_ROWS = {"train": 10003, "test": 3080}
DEFAULT_DIR = Path("data/banking77")


def load_split(split: str, data_dir: Path = DEFAULT_DIR) -> tuple[list[str], list[str]]:
    """Return ``(texts, labels)`` for ``split`` ("train" or "test").

    Raises if the file is missing, the row count differs from the official
    split, or a label falls outside the 77 known intents. A silent mismatch
    would make every downstream number incomparable, so it is an error.
    """
    if split not in EXPECTED_ROWS:
        raise ValueError(f"split must be one of {sorted(EXPECTED_ROWS)}, got {split!r}")
    path = Path(data_dir) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run `python -m src.data.banking77 --download {data_dir}`"
        )
    df = pd.read_csv(path)
    if list(df.columns) != ["text", "category"]:
        raise ValueError(f"{path}: expected columns text,category; got {list(df.columns)}")
    if df["text"].isna().any() or df["category"].isna().any():
        raise ValueError(f"{path}: empty text or label")
    if len(df) != EXPECTED_ROWS[split]:
        raise ValueError(f"{path}: {len(df)} rows, expected {EXPECTED_ROWS[split]}")
    unknown = set(df["category"]) - set(BANKING77_INTENTS)
    if unknown:
        raise ValueError(f"{path}: unknown labels {sorted(unknown)[:5]}")
    return df["text"].astype(str).tolist(), df["category"].astype(str).tolist()


def download(data_dir: Path, timeout_s: float = 60.0) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in EXPECTED_ROWS:
        url = f"{BASE_URL}/{split}.csv"
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            (data_dir / f"{split}.csv").write_bytes(resp.read())
        load_split(split, data_dir)  # validate immediately


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Banking77's official split")
    parser.add_argument("--download", type=Path, default=DEFAULT_DIR, help="target directory")
    args = parser.parse_args()
    download(args.download)
    print(f"Banking77 train/test written to {args.download}")


if __name__ == "__main__":
    main()
