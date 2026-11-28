#!/usr/bin/env python3
"""Compare Tesseract configurations on real CORU crops (CPU, free).

Measures character error rate (CER) and word error rate (WER) against the
publisher's transcription, plus mean word confidence and milliseconds per
crop. The winning configuration becomes the default for the free path; the
numbers land in results/ocr_variants_<commit>.json.

Usage:
    python scripts/benchmark_ocr.py --per-role 25
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.metrics import char_error_rate, word_error_rate
from src.extract.dataset import RAW_DIR, build_manifest, class_counts
from src.extract.ocr import CONFIGS, OcrEngine, get_config, prepare_tessdata, \
    tesseract_version


def commit_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True,
                              cwd=os.path.join(os.path.dirname(__file__), "..")
                              ).stdout.strip()
    except Exception:
        return "unknown"


def _stats(values):
    if not values:
        return {"mean": None, "median": None, "clean_share": None, "n": 0}
    ordered = sorted(values)
    mid = ordered[len(ordered) // 2]
    return {"mean": sum(values) / len(values), "median": mid,
            "clean_share": sum(1 for v in values if v <= 0.15) / len(values),
            "n": len(values)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-role", type=int, default=25)
    ap.add_argument("--configs", default="eng_raw,raw_eng,ara_raw_rtl,"
                                        "ara_eng_raw_nofix,ara_eng_raw_rtl,"
                                        "prep_ara_eng")
    ap.add_argument("--label", default="ocr_variants")
    args = ap.parse_args()

    import zipfile

    prepare_tessdata()
    rows = build_manifest("val", RAW_DIR,
                          {r: args.per_role for r in
                           ("merchant", "date", "total", "no", "item", "other")},
                          seed=7)
    print(f"benchmark crops: {len(rows)} {class_counts(rows)}")
    print(f"tesseract: {tesseract_version()}")

    z = zipfile.ZipFile(os.path.join(RAW_DIR, "OCR_val.zip"))
    images = {r["id"]: z.read(r["image_entry"]) for r in rows}
    from src.extract.normalize import arabic_letter_ratio

    results = {}
    for name in args.configs.split(","):
        cfg = get_config(name)
        engine = OcrEngine(cfg)
        by_script = {"arabic": [], "latin": []}
        cers, wers, confs, times = [], [], [], []
        for row in rows:
            rec = engine.ocr(images[row["id"]])
            cer = char_error_rate(rec["text"], row["gt_text"])
            cers.append(cer)
            wers.append(word_error_rate(rec["text"], row["gt_text"]))
            if rec["conf"] is not None:
                confs.append(rec["conf"])
            times.append(rec["ms"])
            key = "arabic" if arabic_letter_ratio(row["gt_text"]) > 0.3 else "latin"
            by_script[key].append(cer)
        results[name] = {
            "config": cfg.to_dict(),
            "n": len(rows),
            "cer": _stats(cers),
            "wer_mean": sum(wers) / len(wers),
            "cer_by_script": {k: _stats(v) for k, v in by_script.items()},
            "mean_conf": (sum(confs) / len(confs)) if confs else None,
            "ms_per_crop": sum(times) / len(times),
        }
        r = results[name]
        print(f"{name:20s} CER mean {r['cer']['mean']:.3f} "
              f"median {r['cer']['median']:.3f} clean {r['cer']['clean_share']:.2f} | "
              f"ar {r['cer_by_script']['arabic']['mean']:.3f} "
              f"lat {r['cer_by_script']['latin']['mean']:.3f} | "
              f"{r['ms_per_crop']:.0f} ms")

    out = {
        "label": args.label,
        "commit": commit_hash(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": "CORU/ReceiptSense OCR subset (val), real crops",
        "metric_note": "CER/WER against the publisher transcription; clean_share "
                       "is the share of crops with CER <= 0.15",
        "tesseract": tesseract_version(),
        "per_role": args.per_role,
        "variants": results,
    }
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", f"{args.label}_{out['commit']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
