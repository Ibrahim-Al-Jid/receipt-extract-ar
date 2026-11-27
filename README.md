# receipt-extract-ar

Arabic-English receipt and invoice field extraction with confidence calibration and an "abstain and ask" route.

**Status: planning. No results yet.** See [PLAN.md](PLAN.md).

## Idea
Do not train a new OCR. Use existing open Arabic OCR / vision-language models, then measure field-level accuracy, calibrate confidence, and route low-confidence fields to a human. Show the accuracy vs. review-effort tradeoff.

## Layout
    src/extract/     pipeline, field schema, calibration, routing
    eval/            field-level metrics, calibration plots (ECE)
    data/            manifests only; licences in DATA_LICENSES.md
    scripts/
    docs/
    tests/
