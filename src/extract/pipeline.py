"""Baseline pipelines (Phase 2).

Two extractors, both wired to real code now:

- `OcrThenRules`  (P1a): page OCR -> lines -> hand-written rules -> fields.
- `OcrThenTagger` (P1b): page OCR -> lines -> trained line tagger -> fields.

Both run on a CPU with Tesseract, so the free path is runnable to completion
without a GPU. `VlmDirectToJson` (P2) is the paid-GPU switch: a real
implementation behind a lazy import that refuses to run without torch +
transformers on a GPU rather than pretending to work.

Every extractor returns an `ExtractionResult`: the schema Receipt plus the
per-field confidence and timing that calibration and routing need.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence

from . import fields as fld
from . import rules
from .normalize import normalize_currency, normalize_text
from .ocr import PageOcrEngine
from .schema import LineItem, Receipt

_CURRENCIES = ("EGP", "USD", "EUR", "SAR", "AED")


@dataclass
class ExtractionResult:
    receipt: Receipt
    confidence: Dict[str, float] = field(default_factory=dict)
    n_lines: int = 0
    ms: int = 0
    extractor: str = ""

    def to_dict(self) -> dict:
        return {
            "receipt": self.receipt.to_dict(),
            "confidence": self.confidence,
            "n_lines": self.n_lines,
            "ms": self.ms,
            "extractor": self.extractor,
        }


class Extractor(Protocol):
    name: str

    def extract(self, image_path: str) -> ExtractionResult:
        ...


def _detect_currency(lines: Sequence[dict]) -> Optional[str]:
    for line in lines:
        for tok in normalize_text(line["text"]).split():
            cur = normalize_currency(tok)
            if cur in _CURRENCIES:
                return cur
    return None


def _aggregate(lines: Sequence[dict], roles: Sequence[str],
               confs: Sequence[float], name: str, ms: int) -> ExtractionResult:
    """Top-to-bottom lines with a predicted role each -> receipt fields."""
    receipt = Receipt()
    confidence: Dict[str, float] = {}

    def find(role: str, accept, pick_last: bool = False):
        order = range(len(lines) - 1, -1, -1) if pick_last else range(len(lines))
        for i in order:
            if roles[i] != role:
                continue
            value = accept(lines[i]["text"])
            if value in (None, ""):
                continue
            return value, float(confs[i])
        return None

    total = find("total", lambda t: fld.extract_value("total", t), pick_last=True)
    if total:
        receipt.total = float(total[0])
        confidence["total"] = total[1]

    date = find("date", lambda t: fld.extract_value("date", t))
    if date:
        receipt.date = date[0]
        confidence["date"] = date[1]

    no = find("no", lambda t: fld.extract_value("no", t))
    if no:
        receipt.receipt_no = no[0]
        confidence["receipt_no"] = no[1]

    merchant = find("merchant", lambda t: fld.extract_value("merchant", t))
    if merchant:
        receipt.merchant = merchant[0]
        confidence["merchant"] = merchant[1]

    items = []
    for i, line in enumerate(lines):
        if roles[i] != "item":
            continue
        price = fld.extract_value("total", line["text"])
        if price is None:
            continue
        item_name = fld.extract_value("merchant", line["text"]) or line["text"]
        items.append(LineItem(name=item_name, qty=None, price=float(price)))
    if items:
        receipt.line_items = items

    currency = _detect_currency(lines)
    if currency:
        receipt.currency = currency
        confidence["currency"] = 1.0

    return ExtractionResult(receipt=receipt, confidence=confidence,
                            n_lines=len(lines), ms=ms, extractor=name)


class OcrThenRules:
    """P1a: page OCR, then hand-written rules."""

    name = "p1a_ocr_then_rules"

    def __init__(self, engine: Optional[PageOcrEngine] = None):
        self.engine = engine or PageOcrEngine()

    def _classify(self, lines: Sequence[dict]):
        roles, confs = [], []
        cache: Dict[str, tuple] = {}
        for line in lines:
            key = line["text"]
            if key not in cache:
                cache[key] = rules.predict(key, line.get("conf"))
            role, probs = cache[key]
            roles.append(role)
            confs.append(float(probs.get(role, 0.0)))
        return roles, confs

    def extract(self, image_path: str) -> ExtractionResult:
        t0 = time.time()
        with open(image_path, "rb") as f:
            page = self.engine.ocr_page(f.read())
        lines = page["lines"]
        roles, confs = self._classify(lines)
        return _aggregate(lines, roles, confs, self.name,
                          int((time.time() - t0) * 1000))


class OcrThenTagger:
    """P1b: page OCR, then the trained line tagger, then field parsers."""

    name = "p1b_ocr_then_tagger"

    def __init__(self, tagger, engine: Optional[PageOcrEngine] = None):
        self.tagger = tagger
        self.engine = engine or PageOcrEngine()

    def extract(self, image_path: str) -> ExtractionResult:
        from .features import featurize

        t0 = time.time()
        with open(image_path, "rb") as f:
            page = self.engine.ocr_page(f.read())
        lines = page["lines"]
        roles: List[str] = []
        confs: List[float] = []
        if lines:
            docs = [featurize(l["text"], l.get("conf")) for l in lines]
            probs = self.tagger.predict_proba(docs)
            idx = probs.argmax(axis=1)
            roles = [self.tagger.classes[i] for i in idx]
            confs = [float(probs[j, i]) for j, i in enumerate(idx)]
        return _aggregate(lines, roles, confs, self.name,
                          int((time.time() - t0) * 1000))


class VlmDirectToJson:
    """P2: prompt a vision-language model for the receipt JSON directly.

    This is the paid-GPU switch. It needs `torch` and `transformers` plus a
    CUDA device; on the free path it raises instead of degrading silently.
    Set RECEIPT_VLM_MODEL to any instruction-tuned VLM id (see docs/COMPUTE.md).
    """

    name = "p2_vlm_direct_to_json"

    PROMPT = (
        "Extract the receipt fields as JSON with keys merchant, date (YYYY-MM-DD), "
        "total, tax, currency, line_items (name, qty, price). Reply with JSON only."
    )

    def __init__(self, model_id: Optional[str] = None, device: Optional[str] = None):
        self.model_id = model_id or os.environ.get(
            "RECEIPT_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.device = device or os.environ.get("RECEIPT_VLM_DEVICE", "cuda")
        self._model = None
        self._processor = None

    def _load(self):
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as exc:  # pragma: no cover - free path
            raise RuntimeError(
                "P2 (VLM) needs torch + transformers and a GPU. Install with "
                "`pip install torch transformers accelerate` on a GPU runtime, "
                "or stay on the free CPU path (P1a/P1b). See docs/COMPUTE.md."
            ) from exc
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "P2 (VLM) was asked for a CUDA device but none is available. "
                "Use the free CPU path, or run on a GPU runtime."
            )
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForVision2Seq.from_pretrained(
            self.model_id, torch_dtype="auto", device_map=self.device)
        return self._model

    def extract(self, image_path: str) -> ExtractionResult:  # pragma: no cover
        import json as _json

        from PIL import Image

        model = self._load()
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": self.PROMPT}]}]
        prompt = self._processor.apply_chat_template(
            messages, add_generation_prompt=True)
        inputs = self._processor(text=[prompt], images=[image],
                                 return_tensors="pt").to(model.device)
        t0 = time.time()
        out = model.generate(**inputs, max_new_tokens=512)
        text = self._processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        try:
            data = _json.loads(text[text.find("{"): text.rfind("}") + 1])
        except Exception:
            data = {}
        return ExtractionResult(receipt=Receipt.from_dict(data), confidence={},
                                n_lines=0, ms=int((time.time() - t0) * 1000),
                                extractor=self.name)


EXTRACTORS = {
    "p1a_rules": OcrThenRules,
    "p1b_tagger": OcrThenTagger,
    "p2_vlm": VlmDirectToJson,
}


def build_extractor(name: str, **kw):
    """Registry entry point used by scripts and the Colab notebook."""
    try:
        cls = EXTRACTORS[name]
    except KeyError:
        raise SystemExit(f"unknown extractor {name!r}; known: {sorted(EXTRACTORS)}")
    return cls(**kw)
