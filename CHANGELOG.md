# Changelog

- 2026-11-28: Phase 3/4 scaffolding: ECE, reliability tables, temperature
  scaling, review-effort curves (eval/calibration.py, eval/routing.py).
  Synthetic tests only; no model outputs yet.

- 2026-11-28: CORU IE CSV schema verified against the real published file;
  adapter src/extract/coru_adapter.py maps item rows to line_items; receipt-
  level zip schema left for post-download verification.

- 2026-11-28: Phase 2 scaffolding: Extractor interface stubs, scoring runner
  with commit-stamped results, sample-subset builder for CPU smoke runs. No
  model wired, no results claimed.

- 2026-11-28: Phase 0 licences recorded (ReceiptSense/CORU MIT,
  Misraj-DocOCR Apache-2.0, KITAB-Bench MIT) in DATA_LICENSES.md; CORU
  manifest and download script added; no data committed.
- 2026-11-28: Phase 1 done: field schema, Arabic-aware normalisation,
  per-field exact/normalised metrics, unittest suite (passing).
- 2026-11-28: repo skeleton and PLAN (no code, no results).
