# receipt-extract-ar

Arabic-English receipt and invoice field extraction with confidence
calibration and an "abstain and ask" route.

**Status: free path (CPU) runs end to end on real data; numbers below are
measured, commit-stamped, and reproducible with one command.**
See [PLAN.md](PLAN.md) and [docs/COMPUTE.md](docs/COMPUTE.md) for the
paid-GPU switch.

## Idea
Do not train a new OCR. Use existing open OCR plus a small trained line
tagger, then measure field-level accuracy, calibrate confidence, and route
low-confidence fields to a human. Show the accuracy vs. review-effort
tradeoff.

## Headline numbers (real data, CPU)

Measured on the CORU/ReceiptSense OCR subset (real receipt line crops,
CC-BY-4.0; see DATA_LICENSES.md) by `scripts/run_free_path.py`. Full tables:
[results/free_path_cpu_4771f52.md](results/free_path_cpu_4771f52.md)
(commit `4771f52`, 1 vCPU AMD EPYC, no GPU; train 1450 / dev 805 / test 827
crops).

| what | rules (P1a) | trained tagger (P1b) | tagger on gold text (ablation) |
|---|---|---|---|
| line-role accuracy (test) | 0.433 | **0.642** | 0.827 |
| line-role macro-F1 (test) | 0.419 | **0.619** | 0.828 |
| field value, end-to-end micro (test) | **0.442** | 0.368 | 0.421 |

- Tesseract 4.1.1 (ara+eng, raw image, RTL word re-alignment) on line crops:
  CER 0.439 mean / 0.250 median on test; Arabic-script crops 0.525 vs Latin
  0.360; 254 ms/crop on one CPU core. OCR, not the tagger, is the bottleneck:
  the same tagger on the publisher transcription scores 0.827 role accuracy.
- Calibration (temperature 2.80 fitted on dev): ECE on test field values
  0.456 -> **0.255**.
- Review-effort curve (test): reviewing the 10% least-confident fields lifts
  auto-accepted accuracy 0.37 -> 0.41; reviewing 50% lifts it to 0.59.
- Correction loop (Phase 5, SIMULATION - corrections come from gold labels,
  not real human work): retraining with the 80 lowest-confidence dev crops
  corrected did not change test value accuracy (+0.000). Honest negative.
- Rules beat the tagger on end-to-end value accuracy despite worse role
  accuracy because they over-predict the scored classes (merchant/no recall
  0.69/0.84 at precision 0.26/0.34): e2e scoring rewards recall on scored
  fields. This is measured and discussed in the results file, not hidden.

OCR variant comparison (how the default was chosen):
[results/ocr_variants_4771f52.json](results/ocr_variants_4771f52.json).
Preprocessing (grayscale/autocontrast/upscale) made CER *worse* on CORU
crops, so the default is raw image + both languages + RTL re-alignment.

## Reproduce

    # CPU only, no GPU, no paid service. ~15-20 min on one core (mostly OCR).
    python scripts/setup_ocr.py            # tesseract + ara/eng data
    python scripts/run_free_path.py        # download, OCR, train, eval, plots
    python scripts/run_free_path.py --quick   # 3-minute smoke run

Outputs land in `results/` stamped with the commit hash: JSON, markdown
tables, and reliability / review-effort plots (when matplotlib is present).

On Google Colab (free tier), open
[notebooks/colab_free_path.ipynb](notebooks/colab_free_path.ipynb) - same
pipeline, same commands.

## Layout
    src/extract/   schema, normalize (Arabic-aware), ocr (Tesseract + cache),
                   features + line_tagger (numpy softmax regression), rules,
                   fields (value parsers), pipeline (P1a/P1b extractors, P2
                   VLM behind the GPU switch), coru_ocr_adapter, dataset
    eval/          metrics, calibration (ECE, temperature), routing (review
                   curves), report (markdown + plots)
    scripts/       setup_ocr, prepare_coru_ocr, run_ocr (resumable),
                   benchmark_ocr, train_tagger, run_free_path (everything),
                   score_predictions, make_sample, download_receiptsense
    data/          manifests only; raw data and models are git-ignored
    tests/         51 unittests: python -m unittest discover -s tests
    results/       commit-stamped measured numbers

## Limits (read before quoting numbers)
- Line-crop benchmark: CORU's OCR subset ships line crops with
  transcriptions. Whole-page OCR -> line segmentation -> extraction is
  implemented (P1a/P1b extractors + tests) but end-to-end page-level numbers
  need receipt-level images (1-9 GB zips) - the paid/bigger-download path.
- CORU labels merchant/date/total/no/item. Tax is in the schema but
  unlabelled in this dataset, so it is not scored.
- Merchant exact match is harsh (0.17 even given the true role): multi-word
  Arabic names plus OCR noise. Token-level credit would be kinder; we report
  exact match.
- Nothing here measures Egyptian handwritten receipts; that needs the
  project's own labeled set (PLAN Phase 0, still blocked on data collection).
