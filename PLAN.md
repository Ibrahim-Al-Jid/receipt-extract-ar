# PLAN: receipt-extract-ar

Status legend: TODO / DOING / DONE.

## Phase 0: Data and licences [DOING]
- [DONE 2026-11-28] Licences checked and recorded in DATA_LICENSES.md:
  ReceiptSense/CORU (CC-BY-4.0 per current HF metadata; card text says MIT - both recorded in DATA_LICENSES.md), Misraj-DocOCR (Apache-2.0), KITAB-Bench (MIT).
  No data downloaded or committed.
- [DONE 2026-11-28] Candidate public data: ReceiptSense (Arabic-English
  receipts, 20k per its paper, https://arxiv.org/abs/2406.04493).
  Manifest at data/manifests/receiptsense.json; download script at
  scripts/download_receiptsense.py (writes to git-ignored data/raw/).
- Benchmarks for OCR context: Misraj-DocOCR and KITAB-Bench (note: Misraj
  reports problems in the KITAB PDF-to-markdown subset; see DATA_LICENSES.md).
- [BLOCKED: needs user] Own set: photograph 100+ real Egyptian receipts with
  consent, redact personal data, label fields by hand. Only then claim
  anything about Egyptian receipts.

## Phase 1: Schema and metrics [DONE 2026-11-28]
- Fields: merchant, date, total, tax, currency, line items (name, qty,
  price). Exact-match and normalised-match per field.
- Implemented: src/extract/schema.py, src/extract/normalize.py
  (Arabic-Indic digits, tatweel, currency aliases, day-first dates),
  eval/metrics.py, tests/ (all passing).

## Phase 2: Baseline pipelines [DONE 2026-11-28, free path]
- P1: OCR then rules. P2: vision-language model direct to JSON. Pin model
  versions, report cost and latency with hardware.
- [DONE 2026-11-28] Scaffolding: Extractor interface (src/extract/pipeline.py),
  scoring runner scripts/score_predictions.py (writes
  results/<label>_<commit>.json), sample-subset builder scripts/make_sample.py.
- [DONE 2026-11-28] P1 wired and measured on real CORU crops (free CPU path):
  Tesseract OCR (config chosen by measured comparison,
  results/ocr_variants_4771f52.json) then (a) hand rules and (b) a trained
  numpy line tagger. scripts/run_free_path.py runs download -> OCR -> train ->
  eval end to end; real numbers in results/free_path_cpu_4771f52.{json,md}.
- [DONE 2026-11-28] P2 (VLM direct to JSON) implemented behind a lazy import;
  it is the paid-GPU switch and raises on CPU by design (docs/COMPUTE.md).
  No VLM numbers exist; none are claimed.

## Phase 3: Calibration [DONE 2026-11-28]
- Field confidence from model logits or agreement across runs; temperature
  or isotonic calibration; report ECE and reliability plots.
- [DONE 2026-11-28] eval/calibration.py: ECE, reliability-table data,
  temperature scaling + NLL grid search (stdlib only).
- [DONE 2026-11-28] Real calibration: temperature 2.80 fitted on dev, ECE on
  test field values 0.456 -> 0.255; reliability plot
  results/reliability_4771f52.png.

## Phase 4: Abstain-and-ask routing [DONE 2026-11-28]
- Threshold sweep: accuracy of auto-accepted fields vs. share sent to
  review. Report the curve, not a single cherry-picked point.
- [DONE 2026-11-28] eval/routing.py: full threshold-sweep curve from
  (confidence, correct) pairs.
- [DONE 2026-11-28] Real curve on test (results/free_path_cpu_4771f52.md +
  routing_4771f52.png): reviewing 10%/25%/50% of fields lifts auto-accept
  accuracy 0.37 -> 0.41 / 0.46 / 0.59.

## Phase 5: Correction loop [DONE 2026-11-28, first pass]
- Use corrections as training signal for a small adapter or rule updates;
  measure gain on held-out receipts.
- [DONE 2026-11-28] Implemented as a retrain of the line tagger with
  corrected crops (gold labels standing in for human corrections - a
  SIMULATION, labeled as such). First pass: +0.000 test value accuracy from
  correcting the 80 lowest-confidence dev crops. Honest negative; the loop is
  wired so real corrections can replace gold ones.

## Definition of done
Reproducible table per field, calibration plots, review-effort curve,
honest limits (dataset bias, printed vs handwritten).

## Risks
- Crowded space; differentiation is calibration plus Egyptian receipts,
  which needs our own labeled set.
- Personal data in receipts: redact, and publish no raw images.

## Working rules
- Measured numbers only. Every number in this repo comes from a script in
  `src/` or `scripts/` and is stored under `results/` with the commit hash
  that produced it. Nothing is estimated or invented.
- Anything run on simulated or synthetic data is labeled "SIMULATION" or
  "SYNTHETIC" wherever it appears (tables, plots, README).
- Each phase ends with a docs update: PLAN status, CHANGELOG line, README
  steps checked against a clean checkout.
- No secrets, no raw personal data, no third-party data committed unless
  its licence is recorded in `DATA_LICENSES.md`.
