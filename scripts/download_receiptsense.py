#!/usr/bin/env python3
"""Download the ReceiptSense/CORU dataset to data/raw/ (git-ignored).

Licence: MIT (see DATA_LICENSES.md). This script downloads data for local
experiments only; nothing under data/raw/ is ever committed.

Requires: pip install datasets
Usage:    python scripts/download_receiptsense.py
"""
from __future__ import annotations

import json
import os

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW_DIR = os.path.join(REPO_ROOT, "data", "raw", "receiptsense")

DATASET_ID = "abdoelsayed/CORU"  # MIT-licensed, see DATA_LICENSES.md


def main() -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("pip install datasets first")

    os.makedirs(RAW_DIR, exist_ok=True)
    ds = load_dataset(DATASET_ID)
    counts = {split: len(d) for split, d in ds.items()}
    for split, d in ds.items():
        d.save_to_disk(os.path.join(RAW_DIR, split))
    with open(os.path.join(RAW_DIR, "download_report.json"), "w") as f:
        json.dump({"dataset": DATASET_ID, "splits": counts}, f, indent=2)
    print("downloaded", counts)


if __name__ == "__main__":
    main()
