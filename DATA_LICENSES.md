# Data licences

Checked 2026-11-28 against the publisher pages linked below. Verdicts cover
use in this repo (research, no redistribution of raw data; manifests and
scripts only).

## 1. ReceiptSense / CORU (candidate primary dataset)

- URL (dataset): https://huggingface.co/datasets/abdoelsayed/CORU
- URL (code/paper repo): https://github.com/Update-For-Integrated-Business-AI/CORU
- Paper: https://arxiv.org/abs/2406.04493 ("ReceiptSense: Beyond Traditional
  OCR - A Dataset for Receipt Understanding", v2 2025-09-10)
- Licence as found on the Hugging Face dataset card: **MIT License**
  (card metadata `license: mit`; card text: "This dataset is released under
  the MIT License. See LICENSE file for details.").
- Contents per the card: 20,000 annotated receipts (key information
  detection), 30,000 OCR-annotated images, 10,000 item-level annotations,
  1,265 receipt images with 40 QA pairs each. Arabic 53.6% / English 26.2% /
  mixed 20.3%. Publisher notes the datasets were updated to PII-redacted
  versions.
- Verdict: **usable** (MIT). Do not commit images or annotations; download at
  run time via `scripts/download_receiptsense.py`. Attribution required in
  derived reports: cite the paper.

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
