#!/usr/bin/env python3
"""End-to-end free-path run: OCR -> tagger -> fields -> calibration -> routing.

One command reproduces every number the README quotes, on CPU, with no GPU
and no paid service:

    python scripts/run_free_path.py                     # full free-path run
    python scripts/run_free_path.py --quick             # ~3 minute smoke run

Steps
  1. download the CORU OCR zips if missing (git-ignored data/raw/coru/)
  2. build manifests and OCR every crop with Tesseract (cached, resumable)
  3. train the line-role tagger on the train split
  4. evaluate rules vs tagger on dev and test (role + field-value accuracy)
  5. fit temperature on dev, report ECE on test before/after
  6. sweep the abstain-and-ask threshold (review-effort curve)
  7. correction loop: correct the lowest-confidence dev crops (SIMULATION of
     human effort, real data) and measure the retrained model on test

Outputs: results/free_path_<label>_<commit>.json, .md, and reliability /
routing plots when matplotlib is available.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Sequence

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from eval.calibration import find_temperature
from eval.metrics import char_error_rate, classification_metrics, word_error_rate
from eval.report import (calibration_report, plot_reliability, plot_routing,
                         render_markdown, value_metrics)
from eval.routing import operating_point, review_curve
from src.extract import rules
from src.extract.coru_ocr_adapter import ROLES
from src.extract.dataset import (PROC_DIR, RAW_DIR, build_manifest,
                                 class_counts, download_split, load_jsonl,
                                 save_jsonl)
from src.extract.fields import SCORABLE_ROLES, extract_value
from src.extract.features import FEATURE_VERSION, build_vocab, featurize
from src.extract.line_tagger import LineTagger
from src.extract.ocr import OcrEngine, get_config, ocr_manifest, prepare_tessdata


def commit_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True,
                              cwd=os.path.join(os.path.dirname(__file__), "..")
                              ).stdout.strip()
    except Exception:
        return "unknown"


def hardware() -> str:
    cpu = "unknown cpu"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return f"{os.cpu_count()} vCPU, {cpu}, no GPU"


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def docs_for(rows: Sequence[dict], use_gt_text: bool = False) -> List[dict]:
    if use_gt_text:
        return [featurize(r.get("gt_text", "")) for r in rows]
    return [featurize(r.get("ocr_text", ""), r.get("ocr_conf")) for r in rows]


def rules_predict(rows: Sequence[dict]):
    preds, probs = [], []
    for r in rows:
        role, p = rules.predict(r.get("ocr_text", ""), r.get("ocr_conf"))
        preds.append(role)
        probs.append([p.get(c, 0.0) for c in ROLES])
    return preds, np.asarray(probs, dtype=np.float64)


def ocr_quality(rows: Sequence[dict]) -> dict:
    from src.extract.normalize import arabic_letter_ratio

    cers = [char_error_rate(r.get("ocr_text", ""), r.get("gt_text", "")) for r in rows]
    wers = [word_error_rate(r.get("ocr_text", ""), r.get("gt_text", "")) for r in rows]
    confs = [r["ocr_conf"] for r in rows if r.get("ocr_conf") is not None]
    ms = [r.get("ocr_ms") or 0 for r in rows]
    n = max(1, len(rows))
    ordered = sorted(cers)
    by_script = {"arabic": [], "latin": []}
    for r, cer in zip(rows, cers):
        key = "arabic" if arabic_letter_ratio(r.get("gt_text", "")) > 0.3 else "latin"
        by_script[key].append(cer)
    return {
        "n": len(rows),
        "cer": sum(cers) / n,
        "cer_median": ordered[len(ordered) // 2] if ordered else None,
        "clean_share": sum(1 for c in cers if c <= 0.15) / n,
        "cer_arabic": (sum(by_script["arabic"]) / len(by_script["arabic"])
                       if by_script["arabic"] else None),
        "cer_latin": (sum(by_script["latin"]) / len(by_script["latin"])
                      if by_script["latin"] else None),
        "wer": sum(wers) / n,
        "mean_conf": (sum(confs) / len(confs)) if confs else None,
        "ms_per_crop": sum(ms) / n,
    }


def evaluate(rows: Sequence[dict], preds: Sequence[str], probs: np.ndarray) -> dict:
    role_m = classification_metrics([r["role"] for r in rows], preds, ROLES)
    values = value_metrics(rows, preds, probs, extract_value)
    pairs = values.pop("pairs")
    return {"roles": role_m, "values": values, "pairs": pairs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="free_path_cpu")
    ap.add_argument("--ocr-config", default="ara_eng_raw_rtl")
    ap.add_argument("--max-train-item", type=int, default=700)
    ap.add_argument("--max-train-other", type=int, default=150)
    ap.add_argument("--max-dev-item", type=int, default=300)
    ap.add_argument("--max-dev-other", type=int, default=150)
    ap.add_argument("--max-test-item", type=int, default=300)
    ap.add_argument("--max-test-other", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--correction-fraction", type=float, default=0.10)
    ap.add_argument("--no-corrections", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="tiny caps for a fast smoke run")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    if args.quick:
        args.max_train_item, args.max_train_other = 60, 20
        args.max_dev_item, args.max_dev_other = 30, 15
        args.max_test_item, args.max_test_other = 30, 15
        args.epochs = 8

    t_start = time.time()
    prepare_tessdata()
    engine = OcrEngine(get_config(args.ocr_config))

    caps = {
        "train": {"item": args.max_train_item,
                  **{r: args.max_train_other for r in ROLES if r != "item"}},
        "val": {"item": args.max_dev_item,
                **{r: args.max_dev_other for r in ROLES if r != "item"}},
        "test": {"item": args.max_test_item,
                 **{r: args.max_test_other for r in ROLES if r != "item"}},
    }

    rows: Dict[str, List[dict]] = {}
    ocr_rows: Dict[str, List[dict]] = {}
    timing: Dict[str, float] = {}
    for split in ("train", "val", "test"):
        zip_file = os.path.join(RAW_DIR, f"OCR_{split}.zip")
        if not os.path.exists(zip_file):
            download_split(split, RAW_DIR)
        manifest_path = os.path.join(PROC_DIR, f"coru_ocr_{split}.jsonl")
        rows[split] = build_manifest(split, RAW_DIR, caps[split])
        save_jsonl(rows[split], manifest_path)
        print(f"{split}: {len(rows[split])} crops {class_counts(rows[split])}")
        t0 = time.time()
        ocr_rows[split] = ocr_manifest(
            rows[split], RAW_DIR, engine,
            os.path.join(PROC_DIR, f"ocr_{split}_{args.ocr_config}.jsonl"))
        timing[f"ocr_{split}_s"] = time.time() - t0

    # ---- OCR quality (real crops vs publisher transcription) ------------
    quality = {split: ocr_quality(ocr_rows[split]) for split in ocr_rows}
    for split, q in quality.items():
        print(f"OCR {split}: CER {q['cer']:.3f} WER {q['wer']:.3f} "
              f"conf {q['mean_conf']} {q['ms_per_crop']:.0f} ms/crop")

    train_rows, dev_rows, test_rows = (ocr_rows["train"], ocr_rows["val"],
                                       ocr_rows["test"])

    # ---- train the tagger on OCR text ----------------------------------
    t0 = time.time()
    train_docs = docs_for(train_rows)
    vocab = build_vocab(train_docs, min_count=2, max_features=40000)
    tagger = LineTagger(epochs=args.epochs).fit(
        train_docs, [r["role"] for r in train_rows], vocab)
    timing["train_s"] = time.time() - t0
    print(f"tagger trained: {len(vocab)} features in {timing['train_s']:.1f}s")

    results: Dict[str, dict] = {}
    role_blocks: Dict[str, dict] = {}
    value_blocks: Dict[str, dict] = {}

    # ---- dev/test: rules vs tagger -------------------------------------
    for split, split_rows in (("dev", dev_rows), ("test", test_rows)):
        preds_r, probs_r = rules_predict(split_rows)
        res_r = evaluate(split_rows, preds_r, probs_r)
        role_blocks.setdefault("p1a_rules", {})[split] = res_r["roles"]
        value_blocks.setdefault("p1a_rules", {})[split] = res_r["values"]

        docs = docs_for(split_rows)
        probs_t = tagger.predict_proba(docs)
        preds_t = [tagger.classes[i] for i in probs_t.argmax(axis=1)]
        res_t = evaluate(split_rows, preds_t, probs_t)
        role_blocks.setdefault("p1b_tagger", {})[split] = res_t["roles"]
        value_blocks.setdefault("p1b_tagger", {})[split] = res_t["values"]
        if split == "test":
            test_preds, test_probs, test_pairs = preds_t, probs_t, res_t["pairs"]

        print(f"[{split}] role acc: rules {res_r['roles']['accuracy']:.3f} "
              f"tagger {res_t['roles']['accuracy']:.3f} | "
              f"value e2e: rules "
              f"{res_r['values']['end_to_end']['micro']['accuracy']:.3f} "
              f"tagger {res_t['values']['end_to_end']['micro']['accuracy']:.3f}")

    # ---- oracle-text ablation (publisher transcription, no OCR error) ---
    oracle = LineTagger(epochs=args.epochs).fit(
        docs_for(train_rows, True), [r["role"] for r in train_rows],
        build_vocab(docs_for(train_rows, True), min_count=2))
    o_docs = docs_for(test_rows, True)
    o_probs = oracle.predict_proba(o_docs)
    o_preds = [oracle.classes[i] for i in o_probs.argmax(axis=1)]
    res_o = evaluate(test_rows, o_preds, o_probs)
    role_blocks["p1b_tagger_oracle_text"] = {"test": res_o["roles"]}
    value_blocks["p1b_tagger_oracle_text"] = {"test": res_o["values"]}
    print(f"[test] oracle-text role acc {res_o['roles']['accuracy']:.3f} | "
          f"value e2e {res_o['values']['end_to_end']['micro']['accuracy']:.3f}")

    # ---- calibration: temperature on dev, ECE on test -------------------
    dev_docs = docs_for(dev_rows)
    dev_logits = tagger.predict_logits(dev_docs)
    gold_idx = [ROLES.index(r["role"]) for r in dev_rows]
    temperature = find_temperature(dev_logits.tolist(), gold_idx)
    test_logits = tagger.predict_logits(docs_for(test_rows))
    probs_before = softmax(test_logits)
    probs_after = softmax(test_logits / temperature)

    preds_idx = probs_before.argmax(axis=1)
    test_preds = [ROLES[i] for i in preds_idx]
    vals_before = value_metrics(test_rows, test_preds, probs_before, extract_value)
    vals_after = value_metrics(test_rows, test_preds, probs_after, extract_value)
    pairs_before = vals_before.pop("pairs")
    pairs_after = vals_after.pop("pairs")
    cal = calibration_report(pairs_before, pairs_after, temperature)
    print(f"temperature {temperature:.2f} | ECE {cal['ece_before']:.3f} -> "
          f"{cal['ece_after']:.3f} on {cal['n']} field values")

    # ---- routing -------------------------------------------------------
    curve = review_curve(pairs_after, steps=21)
    ops = [operating_point(pairs_after, f) for f in (0.10, 0.25, 0.50)]
    routing = {"curve": curve, "operating_points": ops}

    # ---- correction loop (Phase 5) -------------------------------------
    correction = None
    if not args.no_corrections:
        dev_probs = softmax(dev_logits / temperature)
        dev_conf = dev_probs.max(axis=1)
        n_correct = max(1, int(len(dev_rows) * args.correction_fraction))
        order = np.argsort(dev_conf)[:n_correct]
        corrected = [dict(dev_rows[i]) for i in order]   # human fixes the label
        aug_rows = list(train_rows) + corrected * 3      # weight corrections 3x
        aug_docs = docs_for(aug_rows)
        aug_vocab = build_vocab(aug_docs, min_count=2, max_features=40000)
        retrained = LineTagger(epochs=args.epochs).fit(
            aug_docs, [r["role"] for r in aug_rows], aug_vocab)
        r_probs = retrained.predict_proba(docs_for(test_rows))
        r_preds = [retrained.classes[i] for i in r_probs.argmax(axis=1)]
        r_vals = value_metrics(test_rows, r_preds, r_probs, extract_value)
        r_pairs = r_vals.pop("pairs")
        before = vals_after["end_to_end"]["micro"]["accuracy"]
        after = r_vals["end_to_end"]["micro"]["accuracy"]
        correction = {
            "n_corrected": len(corrected),
            "fraction": args.correction_fraction,
            "selection": "lowest-confidence dev crops",
            "label": "SIMULATION: corrections are the gold labels, not real human work",
            "before": before,
            "after": after,
            "delta": after - before,
            "ece_before": cal["ece_after"],
            "ece_after": calibration_report(r_pairs, r_pairs, 1.0)["ece_before"],
            "test_values": r_vals["end_to_end"],
        }
        print(f"correction loop: {len(corrected)} corrected crops -> test value "
              f"accuracy {before:.3f} -> {after:.3f} ({after - before:+.4f})")

    # ---- write results -------------------------------------------------
    commit = commit_hash()
    results = {
        "meta": {
            "label": args.label,
            "commit": commit,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hardware": hardware(),
            "ocr_config": args.ocr_config,
            "ocr_engine": "tesseract (see results/ocr_variants_*.json)",
            "feature_version": FEATURE_VERSION,
            "n_train": len(train_rows),
            "n_dev": len(dev_rows),
            "n_test": len(test_rows),
            "train_roles": class_counts(train_rows),
            "dev_roles": class_counts(dev_rows),
            "test_roles": class_counts(test_rows),
            "dataset": "CORU/ReceiptSense OCR subset (real crops, CC-BY-4.0)",
            "epochs": args.epochs,
            "wall_clock_s": round(time.time() - t_start, 1),
            "timing": {k: round(v, 1) for k, v in timing.items()},
        },
        "ocr_quality": quality,
        "role_classification": role_blocks,
        "field_values": value_blocks,
        "calibration": cal,
        "routing": routing,
        "correction_loop": correction,
        "limits": [
            "Line-crop benchmark, not full-page OCR: CORU's OCR subset ships "
            "line crops with transcriptions, so page segmentation is exercised "
            "by tests and the P1 extractors, not measured here.",
            "The CORU label set has merchant/date/total/no/item. Tax is in the "
            "schema but has no labels in this dataset, so it is not scored.",
            "Field values are compared after the same parser on both sides; "
            "that isolates OCR and role error, and is documented in "
            "src/extract/fields.py.",
            "Corrections in the Phase 5 loop come from gold labels; the "
            "measured gain is a simulation of human correction effort.",
        ],
    }

    os.makedirs(args.results_dir, exist_ok=True)
    json_path = os.path.join(args.results_dir, f"{args.label}_{commit}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    md_path = os.path.join(args.results_dir, f"{args.label}_{commit}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(results))

    rel = plot_reliability(pairs_before, pairs_after,
                           os.path.join(args.results_dir,
                                        f"reliability_{commit}.png"))
    rout = plot_routing(curve, os.path.join(args.results_dir,
                                            f"routing_{commit}.png"))
    print(f"written: {json_path}")
    print(f"written: {md_path}")
    if rel:
        print(f"written: {rel}")
    if rout:
        print(f"written: {rout}")
    print(f"total wall clock: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
