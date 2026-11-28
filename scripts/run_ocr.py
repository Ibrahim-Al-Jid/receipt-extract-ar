#!/usr/bin/env python3
"""Run Tesseract over a crop manifest and write OCR text + confidence.

Resumable: crops already in the output file are skipped, so a long CPU run
can be interrupted and restarted.

Usage:
    python scripts/run_ocr.py --manifest data/processed/coru_ocr_val.jsonl \
        --out data/processed/ocr_val.jsonl --config prep_ara_eng
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract.dataset import RAW_DIR, load_jsonl
from src.extract.ocr import OcrEngine, get_config, ocr_manifest, prepare_tessdata


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="prep_ara_eng")
    ap.add_argument("--progress-every", type=int, default=200)
    args = ap.parse_args()

    rows = load_jsonl(args.manifest)
    prepare_tessdata()
    engine = OcrEngine(get_config(args.config))
    ocr_manifest(rows, RAW_DIR, engine, args.out,
                 progress_every=args.progress_every)


if __name__ == "__main__":
    main()
