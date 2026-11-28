# Compute paths

Everything in `scripts/run_free_path.py` runs on free compute. The paid
path is a single switch, documented here and never required.

## Free path (default, fully executed)

- **Local CPU**: one core is enough; the full run is ~15-20 min, dominated
  by Tesseract OCR (~250 ms per line crop). Training the line tagger is
  seconds (numpy softmax regression, no GPU code anywhere).
- **Google Colab free tier**: open `notebooks/colab_free_path.ipynb` and
  run the cells in order. It clones the repo, installs nothing paid
  (Tesseract via apt, ara data via download), and runs the same script.
  A free Colab CPU finishes the full run in roughly the same time.

Free-path results are in `results/free_path_cpu_<commit>.md`.

## Paid-GPU path (single switch, not executed here)

The P2 baseline is a vision-language model prompted directly for the receipt
JSON (`VlmDirectToJson` in `src/extract/pipeline.py`). It is a real
implementation, gated so it never pretends to run on CPU:

    pip install torch transformers accelerate
    export RECEIPT_VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct   # the switch
    python -c "from src.extract.pipeline import build_extractor as b; \
               print(b('p2_vlm').extract('receipt.jpg').to_dict())"

Expected gains vs. the free path, based on the published model card and the
ReceiptSense paper (NOT measured by this repo; treat as motivation, not
results):

- whole-page extraction without a separate line-segmentation step, so no
  line-crop benchmark is needed and page-level numbers become possible;
- much better Arabic reading than Tesseract on noisy crops (our measured
  Tesseract CER on Arabic-script crops is ~0.52; a modern VLM is expected
  to be far lower, but we claim no number until we run it);
- per-page latency of seconds on a T4/L4 instead of per-line Tesseract plus
  page OCR, at cloud GPU prices of roughly $0.5-1/hour on demand.

What a GPU does NOT change: the schema, metrics, calibration and routing
code. The VLM's JSON output is parsed into the same `Receipt` schema and
scored by the same `eval/` code, so numbers are directly comparable.

Cost guardrail: the default path in every script and notebook is the free
one. Running P2 requires explicitly installing torch/transformers and
choosing a GPU runtime; nothing in the repo creates accounts, keys, or
charges.
