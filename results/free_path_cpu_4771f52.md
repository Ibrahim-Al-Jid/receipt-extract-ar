# Free-path run: free_path_cpu

- commit: `4771f52`
- generated: 2026-11-28T08:18:36+0200
- hardware: 1 vCPU, AMD EPYC 9655 96-Core Processor, no GPU
- OCR config: `ara_eng_raw_rtl` (tesseract (see results/ocr_variants_*.json))
- train crops: 1450 ({'item': 700, 'other': 150, 'date': 150, 'merchant': 150, 'no': 150, 'total': 150})
- dev crops: 805, test crops: 827

## OCR quality (real CORU crops, vs publisher transcription)

| split | crops | CER mean | CER median | clean share | CER arabic | CER latin | mean word conf | ms/crop |
|---|---|---|---|---|---|---|---|---|
| train | 1450 | 0.406 | 0.267 | 0.39 | 0.479 | 0.341 | 0.658 | 243 |
| val | 805 | 0.422 | 0.294 | 0.37 | 0.496 | 0.356 | 0.639 | 249 |
| test | 827 | 0.439 | 0.250 | 0.39 | 0.525 | 0.360 | 0.647 | 254 |

## Line-role classification on test (p1a_rules)

accuracy 0.433 | macro-F1 0.419 | n=827

| role | precision | recall | F1 | support |
|---|---|---|---|---|
| merchant | 0.256 | 0.688 | 0.373 | 77 |
| date | 0.897 | 0.719 | 0.798 | 146 |
| total | 0.616 | 0.592 | 0.604 | 130 |
| no | 0.344 | 0.841 | 0.488 | 107 |
| item | 1.000 | 0.087 | 0.160 | 300 |
| other | 0.078 | 0.104 | 0.089 | 67 |

## Line-role classification on test (p1b_tagger)

accuracy 0.642 | macro-F1 0.619 | n=827

| role | precision | recall | F1 | support |
|---|---|---|---|---|
| merchant | 0.328 | 0.545 | 0.410 | 77 |
| date | 0.915 | 0.808 | 0.858 | 146 |
| total | 0.673 | 0.538 | 0.598 | 130 |
| no | 0.677 | 0.589 | 0.630 | 107 |
| item | 0.652 | 0.673 | 0.662 | 300 |
| other | 0.571 | 0.537 | 0.554 | 67 |

## Line-role classification on test (p1b_tagger_oracle_text)

accuracy 0.827 | macro-F1 0.828 | n=827

| role | precision | recall | F1 | support |
|---|---|---|---|---|
| merchant | 0.611 | 0.753 | 0.674 | 77 |
| date | 0.953 | 0.979 | 0.966 | 146 |
| total | 0.877 | 0.823 | 0.849 | 130 |
| no | 0.858 | 0.850 | 0.854 | 107 |
| item | 0.788 | 0.770 | 0.779 | 300 |
| other | 0.885 | 0.806 | 0.844 | 67 |

## Field values on test (p1a_rules)

| field | n | accuracy given true role | end-to-end accuracy |
|---|---|---|---|
| total | 130 | 0.523 | 0.462 |
| date | 123 | 0.561 | 0.553 |
| merchant | 77 | 0.169 | 0.169 |
| no | 107 | 0.505 | 0.486 |
| **micro** | 437 | **0.467** | **0.442** |

## Field values on test (p1b_tagger)

| field | n | accuracy given true role | end-to-end accuracy |
|---|---|---|---|
| total | 130 | 0.523 | 0.377 |
| date | 123 | 0.561 | 0.545 |
| merchant | 77 | 0.169 | 0.078 |
| no | 107 | 0.505 | 0.364 |
| **micro** | 437 | **0.467** | **0.368** |

## Field values on test (p1b_tagger_oracle_text)

| field | n | accuracy given true role | end-to-end accuracy |
|---|---|---|---|
| total | 130 | 0.523 | 0.446 |
| date | 123 | 0.561 | 0.561 |
| merchant | 77 | 0.169 | 0.104 |
| no | 107 | 0.505 | 0.458 |
| **micro** | 437 | **0.467** | **0.421** |

## Calibration (test, value-level confidence)

- temperature fitted on dev: 2.8
- ECE before: 0.456
- ECE after:  0.255
- pairs: 437

| confidence bin | mean conf | accuracy | n |
|---|---|---|---|
| [0.2,0.3) | 0.260 | 0.038 | 52 |
| [0.3,0.4) | 0.344 | 0.161 | 56 |
| [0.4,0.5) | 0.453 | 0.148 | 54 |
| [0.5,0.6) | 0.544 | 0.222 | 45 |
| [0.6,0.7) | 0.645 | 0.333 | 48 |
| [0.7,0.8) | 0.749 | 0.478 | 46 |
| [0.8,0.9) | 0.850 | 0.568 | 44 |
| [0.9,1.0) | 0.956 | 0.750 | 92 |

## Review-effort curve (test)

| threshold | auto-accept accuracy | auto-accept share | n accepted |
|---|---|---|---|
| 0.0 | 0.368 | 1.000 | 437 |
| 0.05 | 0.368 | 1.000 | 437 |
| 0.1 | 0.368 | 1.000 | 437 |
| 0.15 | 0.368 | 1.000 | 437 |
| 0.2 | 0.368 | 1.000 | 437 |
| 0.25 | 0.388 | 0.950 | 415 |
| 0.3 | 0.413 | 0.881 | 385 |
| 0.35 | 0.440 | 0.796 | 348 |
| 0.4 | 0.456 | 0.753 | 329 |
| 0.45 | 0.482 | 0.693 | 303 |
| 0.5 | 0.516 | 0.629 | 275 |
| 0.55 | 0.554 | 0.574 | 251 |
| 0.6 | 0.574 | 0.526 | 230 |
| 0.65 | 0.619 | 0.462 | 202 |
| 0.7 | 0.637 | 0.416 | 182 |
| 0.75 | 0.665 | 0.362 | 158 |
| 0.8 | 0.691 | 0.311 | 136 |
| 0.85 | 0.713 | 0.263 | 115 |
| 0.9 | 0.750 | 0.211 | 92 |
| 0.95 | 0.782 | 0.126 | 55 |
| 1.0 | - | 0.000 | 0 |

| review share | auto-accept accuracy |
|---|---|
| 0.1 | 0.407 |
| 0.25 | 0.457 |
| 0.5 | 0.592 |

## Correction loop (Phase 5, SIMULATION of human corrections)

- corrected crops added: 80 (10% of dev, lowest confidence first)
- test value accuracy before: 0.368
- test value accuracy after:  0.368
- delta: +0.0000

## Limits

- Line-crop benchmark, not full-page OCR: CORU's OCR subset ships line crops with transcriptions, so page segmentation is exercised by tests and the P1 extractors, not measured here.
- The CORU label set has merchant/date/total/no/item. Tax is in the schema but has no labels in this dataset, so it is not scored.
- Field values are compared after the same parser on both sides; that isolates OCR and role error, and is documented in src/extract/fields.py.
- Corrections in the Phase 5 loop come from gold labels; the measured gain is a simulation of human correction effort.
