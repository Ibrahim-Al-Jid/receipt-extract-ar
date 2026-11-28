#!/usr/bin/env python3
"""Prepare Tesseract language data for the free path.

Copies `eng.traineddata` and the `configs/` directory from the system
Tesseract install and downloads `ara.traineddata` (Apache-2.0 model data)
into git-ignored `data/raw/tessdata/`.

Usage: python scripts/setup_ocr.py [--tessdata DIR]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract.ocr import (DEFAULT_TESSDATA, prepare_tessdata,
                             tesseract_available, tesseract_version)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tessdata", default=DEFAULT_TESSDATA)
    args = ap.parse_args()

    if not tesseract_available():
        raise SystemExit(
            "tesseract is not on PATH. Debian/Ubuntu: "
            "apt-get install -y tesseract-ocr  (Colab has it preinstalled)")
    print(f"tesseract: {tesseract_version()}")
    dest = prepare_tessdata(args.tessdata)
    langs = sorted(f[:-12] for f in os.listdir(dest) if f.endswith(".traineddata"))
    print(f"tessdata ready at {dest}: {langs}")


if __name__ == "__main__":
    main()
