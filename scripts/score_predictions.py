#!/usr/bin/env python3
"""Score predictions against gold labels, per PLAN working rules.

Inputs are JSONL files, one Receipt dict per line (src/extract/schema.py),
aligned by the shared "id" key. Writes the table to
results/<field_scores>_<commit>.json so every reported number carries the
commit that produced it.

Usage:
    python scripts/score_predictions.py GOLD.jsonl PRED.jsonl [--label NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract.schema import Receipt
from eval.metrics import field_scores


def _load_jsonl(path: str) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[d["id"]] = Receipt.from_dict(d)
    return out


def _commit_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
            cwd=os.path.join(os.path.dirname(__file__), ".."),
        ).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gold")
    ap.add_argument("pred")
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    gold, pred = _load_jsonl(args.gold), _load_jsonl(args.pred)
    ids = sorted(gold)
    missing = [i for i in ids if i not in pred]
    if missing:
        raise SystemExit(f"predictions missing ids: {missing[:5]}...")

    scores = field_scores([gold[i] for i in ids], [pred[i] for i in ids])
    commit = _commit_hash()
    out = {
        "label": args.label,
        "commit": commit,
        "n_receipts": len(ids),
        "fields": scores,
    }
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", f"field_scores_{args.label}_{commit}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
