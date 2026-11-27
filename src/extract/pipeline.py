"""Baseline pipeline interfaces (Phase 2 scaffolding).

An Extractor turns a receipt image path into a Receipt prediction.
No baseline is wired up yet; both are stubs so the interfaces are fixed
before models are chosen. Wiring a real OCR engine or VLM happens when a
compute path is decided. No results are claimed from stubs.
"""
from __future__ import annotations

from typing import Protocol

from .schema import Receipt


class Extractor(Protocol):
    name: str

    def extract(self, image_path: str) -> Receipt:
        ...


class OcrThenRules:
    """P1: run an OCR engine over the image, then apply extraction rules."""

    name = "p1_ocr_then_rules"

    def extract(self, image_path: str) -> Receipt:
        raise NotImplementedError(
            "OCR engine not wired yet; see PLAN.md Phase 2"
        )


class VlmDirectToJson:
    """P2: prompt a vision-language model for the receipt JSON directly."""

    name = "p2_vlm_direct_to_json"

    def extract(self, image_path: str) -> Receipt:
        raise NotImplementedError(
            "VLM not wired yet; see PLAN.md Phase 2"
        )
