#!/usr/bin/env python3
"""Train the line-role tagger on real CORU crop OCR.

Inputs are OCR JSONL files produced by scripts/run_ocr.py (which carry
`ocr_text`, `ocr_conf` and the publisher's role label). The model and its
vocabulary are written to git-ignored data/models/; the dev metrics are
written to results/ with the commit hash.

Usage:
    python scripts/train_tagger.py --train data/processed/ocr_train.jsonl \
        --dev data/processed/ocr_val.jsonl --out data/models/tagger.npz
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.metrics import classification_metrics
from src.extract.coru_ocr_adapter import ROLES
from src.extract.dataset import class_counts, load_jsonl
from src.extract.features import FEATURE_VERSION, build_vocab, featurize
from src.extract.line_tagger import LineTagger


def commit_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True,
                              cwd=os.path.join(os.path.dirname(__file__), "..")
                              ).stdout.strip()
    except Exception:
        return "unknown"


def docs_for(rows, use_gt_text: bool = False):
    if use_gt_text:
        return [featurize(r.get("gt_text", "")) for r in rows]
    return [featurize(r.get("ocr_text", ""), r.get("ocr_conf")) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", default="data/models/tagger.npz")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--max-features", type=int, default=40000)
    ap.add_argument("--use-gt-text", action="store_true",
                    help="train on the publisher transcription instead of OCR text")
    ap.add_argument("--label", default="train_tagger")
    args = ap.parse_args()

    train_rows, dev_rows = load_jsonl(args.train), load_jsonl(args.dev)
    print(f"train {len(train_rows)} {class_counts(train_rows)}")
    print(f"dev   {len(dev_rows)} {class_counts(dev_rows)}")

    train_docs = docs_for(train_rows, args.use_gt_text)
    vocab = build_vocab(train_docs, min_count=args.min_count,
                        max_features=args.max_features)
    print(f"vocabulary: {len(vocab)} features (feature set v{FEATURE_VERSION})")

    t0 = time.time()
    model = LineTagger(epochs=args.epochs).fit(
        train_docs, [r["role"] for r in train_rows], vocab)
    train_s = time.time() - t0

    dev_docs = docs_for(dev_rows, args.use_gt_text)
    probs = model.predict_proba(dev_docs)
    preds = [model.classes[i] for i in probs.argmax(axis=1)]
    metrics = classification_metrics([r["role"] for r in dev_rows], preds, ROLES)
    print(f"dev role accuracy {metrics['accuracy']:.3f}  "
          f"macro-F1 {metrics['macro_f1']:.3f}  ({train_s:.1f}s to train)")

    model.save(args.out, meta={"train_rows": len(train_rows),
                               "dev_rows": len(dev_rows),
                               "use_gt_text": args.use_gt_text,
                               "feature_version": FEATURE_VERSION})
    out = {
        "label": args.label,
        "commit": commit_hash(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "use_gt_text": args.use_gt_text,
        "features": len(vocab),
        "train_seconds": round(train_s, 1),
        "dev": metrics,
        "model_path": args.out,
    }
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", f"{args.label}_{out['commit']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
