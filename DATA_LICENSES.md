# Data licences

Checked 2026-11-28 against the publisher pages linked below. Verdicts cover
use in this repo (research, no redistribution of raw data; manifests and
scripts only).

## 1. ReceiptSense / CORU (candidate primary dataset)

- URL (dataset): https://huggingface.co/datasets/abdoelsayed/CORU
- URL (code/paper repo): https://github.com/Update-For-Integrated-Business-AI/CORU
- Paper: https://arxiv.org/abs/2406.04493 ("ReceiptSense: Beyond Traditional
  OCR - A Dataset for Receipt Understanding", v2 2025-09-10)
- Licence: **CC-BY-4.0** per the current Hugging Face dataset metadata
  (`license: cc-by-4.0`, verified via the HF API on 2026-11-28, dataset
  lastModified 2026-11-12). The card text still says "released under the MIT
  License" and an earlier version of this file recorded MIT from the card
  YAML; the structured metadata is newer and stricter, so we treat
  **CC-BY-4.0** as binding. Both permit use with attribution; neither allows
  relicensing, so no images or annotations are committed.
- Contents per the card: 20,000 annotated receipts (key information
  detection), 30,000 OCR-annotated images, 10,000 item-level annotations,
  1,265 receipt images with 40 QA pairs each. Arabic 53.6% / English 26.2% /
  mixed 20.3%. Publisher notes the datasets were updated to PII-redacted
  versions.
- Verdict: **usable with attribution** (CC-BY-4.0). Do not commit images or
  annotations; download at run time via `scripts/prepare_coru_ocr.py
  --download` (OCR subset) or `scripts/download_receiptsense.py`. Attribution
  in derived reports: cite the paper and the dataset.
- What we actually use (2026-11-28): the OCR subset zips (train/val/test,
  ~260 MB total): per-line crops with publisher transcriptions. The
  receipt-level zips (1-9 GB) are not downloaded by the free path.

## 2. Misraj-DocOCR (OCR context benchmark only)

- URL: https://huggingface.co/datasets/Misraj/Misraj-DocOCR
- Companion paper: https://arxiv.org/abs/2509.18174 (Baseer)
- Licence as found on the dataset card and publisher site
  (https://misraj.ai/en/research/benchmarks/misraj-dococr): **Apache-2.0**.
- 400 expert-verified Arabic document pages (real + synthetic) with Markdown
  ground truth. Not receipt data; used only as OCR context, if at all.
- Verdict: **usable** (Apache-2.0) for evaluation context. Nothing downloaded
  or committed.

## 3. KITAB-Bench (OCR context benchmark only)

- URL (collection): https://huggingface.co/collections/ahmedheakl/kitab-bench
- URL (code): https://github.com/mbzuai-oryx/KITAB-Bench
- Paper: https://arxiv.org/abs/2502.14949 (ACL 2025 Findings)
- Licence as found: dataset card `license: mit`; GitHub repo carries an
  **MIT License**.
- Note recorded in PLAN: Misraj (Baseer paper, arXiv:2509.18174) reports
  ground-truth problems in the KITAB PDF-to-markdown subset (hallucinated
  reference text, missing page numbers, omitted small print) and published a
  corrected version at
  https://huggingface.co/datasets/Misraj/KITAB_pdf_to_markdown_reviewed.
  Treat that subset with care.
- Verdict: **usable** (MIT) for evaluation context. Nothing downloaded or
  committed. Not receipt data.

## 4. Own Egyptian receipt set (planned, not started)

- Source: photographs of real Egyptian receipts collected with consent.
- Not started; blocked on collection. Personal data must be redacted and no
  raw images will be published (see PLAN.md risks).
