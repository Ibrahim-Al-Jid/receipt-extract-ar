# PLAN: receipt-extract-ar

Status legend: TODO / DOING / DONE.

## Phase 0: Data and licences [DOING]
- [DONE 2026-11-28] Licences checked and recorded in DATA_LICENSES.md:
  ReceiptSense/CORU (MIT), Misraj-DocOCR (Apache-2.0), KITAB-Bench (MIT).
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

## Phase 2: Baseline pipelines [DOING]
- P1: OCR then rules. P2: vision-language model direct to JSON. Pin model
  versions, report cost and latency with hardware.
- [DONE 2026-11-28] Scaffolding: Extractor interface (src/extract/pipeline.py,
  stubs only, no model wired), scoring runner scripts/score_predictions.py
  (writes results/<label>_<commit>.json), sample-subset builder
  scripts/make_sample.py (streams a few hundred CORU receipts instead of the
  full download, for CPU smoke runs).
- [BLOCKED: compute decision with user] Real baseline runs. Full VLM
  baselines need GPU; deferred until a compute path is chosen. No model
  numbers exist yet and none are claimed.

## Phase 3: Calibration [DOING]
- Field confidence from model logits or agreement across runs; temperature
  or isotonic calibration; report ECE and reliability plots.
- [DONE 2026-11-28] eval/calibration.py: ECE, reliability-table data,
  temperature scaling + NLL grid search (stdlib only). Tested on SYNTHETIC
  pairs only; no model confidence exists yet, no results claimed.
- Plotting (reliability diagrams) deferred: needs matplotlib on the compute
  path.

## Phase 4: Abstain-and-ask routing [DOING]
- Threshold sweep: accuracy of auto-accepted fields vs. share sent to
  review. Report the curve, not a single cherry-picked point.
- [DONE 2026-11-28] eval/routing.py: full threshold-sweep curve from
  (confidence, correct) pairs. Tested on SYNTHETIC pairs only.

## Phase 5: Correction loop [TODO]
- Use corrections as training signal for a small adapter or rule updates;
  measure gain on held-out receipts.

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
