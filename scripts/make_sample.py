#!/usr/bin/env python3
"""Build a small sample subset of ReceiptSense/CORU for CPU smoke runs.

Streams the dataset from Hugging Face (no full 16 GB download), takes the
first N examples of the requested split, and writes images plus their raw
metadata under data/raw/sample/ (git-ignored, never committed).

Licence: MIT (see DATA_LICENSES.md). Requires: pip install datasets pillow
Usage: python scripts/make_sample.py [--n 300] [--split train]
"""
from __future__ import annotations

import argparse
import json
import os

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT_DIR = os.path.join(REPO_ROOT, "data", "raw", "sample")

DATASET_ID = "abdoelsayed/CORU"  # MIT-licensed, see DATA_LICENSES.md


IE_CSVS = ["train", "val", "test"]  # small item-level CSVs (~1 MB total)


def fetch_ie_csvs() -> None:
    """Download the small IE CSVs with stdlib only (no datasets install)."""
    import urllib.request
    os.makedirs(OUT_DIR, exist_ok=True)
    for split in IE_CSVS:
        url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/IE/{split}.csv"
        dest = os.path.join(OUT_DIR, f"ie_{split}.csv")
        urllib.request.urlretrieve(url, dest)
        print(f"downloaded {url} -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--split", default="train")
    ap.add_argument("--mode", choices=["images", "ie-csv"], default="images")
    args = ap.parse_args()

    if args.mode == "ie-csv":
        fetch_ie_csvs()
        return

    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("pip install datasets first")

    os.makedirs(OUT_DIR, exist_ok=True)
    stream = load_dataset(DATASET_ID, split=args.split, streaming=True)
    n_written = 0
    with open(os.path.join(OUT_DIR, "sample_meta.jsonl"), "w", encoding="utf-8") as f:
        for i, ex in enumerate(stream):
            if i >= args.n:
                break
            img = ex.get("image")
            name = f"{args.split}_{i:05d}.jpg"
            if img is not None:
                img.save(os.path.join(OUT_DIR, name))
            meta = {k: v for k, v in ex.items() if k != "image"}
            meta["id"] = f"{args.split}_{i:05d}"
            meta["image_file"] = name
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            n_written += 1
    print(json.dumps({"dataset": DATASET_ID, "split": args.split,
                      "requested": args.n, "written": n_written,
                      "out": OUT_DIR}))
    print("NOTE: metadata is raw publisher annotation format; field mapping "
          "into src/extract/schema.py happens in the Phase 2 adapter.")


if __name__ == "__main__":
    main()
