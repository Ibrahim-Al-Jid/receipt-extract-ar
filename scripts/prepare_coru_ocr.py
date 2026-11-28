#!/usr/bin/env python3
"""Build manifests for the CORU/ReceiptSense line-crop OCR subset.

Downloads the OCR zips if needed (git-ignored data/raw/coru/), then writes
one manifest JSONL per split under data/processed/. No images are copied and
nothing is committed.

Usage:
    python scripts/prepare_coru_ocr.py --download
    python scripts/prepare_coru_ocr.py --split val --max-item 1200
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract.dataset import (PROC_DIR, RAW_DIR, build_manifest,
                                 class_counts, download_split, save_jsonl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all",
                    choices=["train", "val", "test", "all"])
    ap.add_argument("--download", action="store_true",
                    help="fetch the OCR zips from Hugging Face first")
    ap.add_argument("--max-item", type=int, default=None,
                    help="cap item (line) crops per split; other roles keep all")
    ap.add_argument("--max-other", type=int, default=None,
                    help="cap each non-item role per split")
    args = ap.parse_args()

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        if args.download:
            download_split(split, RAW_DIR)
        caps = {}
        if args.max_item:
            caps["item"] = args.max_item
        if args.max_other:
            for role in ("merchant", "date", "total", "no", "other"):
                caps[role] = args.max_other
        rows = build_manifest(split, RAW_DIR, caps or None)
        out = os.path.join(PROC_DIR, f"coru_ocr_{split}.jsonl")
        save_jsonl(rows, out)
        print(f"{split}: {len(rows)} crops {class_counts(rows)}")


if __name__ == "__main__":
    main()
