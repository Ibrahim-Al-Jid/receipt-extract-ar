# Changelog

- 2026-11-28: Free path executed end to end on real CORU crops (1450/805/827
  train/dev/test): Tesseract OCR config chosen by measured variant benchmark,
  rules vs trained line tagger (role acc 0.433 vs 0.642, oracle text 0.827),
  calibration (ECE 0.456 -> 0.255 after temperature), review-effort curve,
  Phase 5 correction loop (SIMULATION, +0.000 - honest negative). New modules:
  ocr, features, line_tagger, rules, fields, coru_ocr_adapter, dataset,
  eval/report; scripts: setup_ocr, prepare_coru_ocr, run_ocr, benchmark_ocr,
  train_tagger, run_free_path; Colab notebook; docs/COMPUTE.md. 51 tests pass.
  DATA_LICENSES corrected: CORU card now says CC-BY-4.0.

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
