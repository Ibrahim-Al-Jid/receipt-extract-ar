# receipt-extract-ar

Arabic-English receipt and invoice field extraction with confidence
calibration and an "abstain and ask" route.

**Status: Phase 1 done (schema + metrics). No model results yet.**
See [PLAN.md](PLAN.md).

## Idea
Do not train a new OCR. Use existing open Arabic OCR / vision-language
models, then measure field-level accuracy, calibrate confidence, and route
low-confidence fields to a human. Show the accuracy vs. review-effort
tradeoff.

## Layout
    src/extract/     schema (schema.py), normalisation (normalize.py), calibration, routing
    eval/            field-level metrics (metrics.py), calibration plots (ECE)
    data/            manifests only; licences in DATA_LICENSES.md; raw data git-ignored
    scripts/         download_receiptsense.py (pulls MIT-licensed CORU to data/raw/)
    docs/
    tests/           unittest suite, stdlib only: python -m unittest discover -s tests

## Quick start
    python -m unittest discover -s tests   # run the metric/normalisation tests
    pip install datasets                   # only needed for the next line
    python scripts/download_receiptsense.py  # fetch CORU into git-ignored data/raw/
