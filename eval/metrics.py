"""Field-level metrics (Phase 1).

Two scores per field:
- exact match: raw values equal after only whitespace trim
- normalised match: equal after normalize.py rules

Line items match when the same multiset of (normalised name, qty, price)
tuples appears in both. Missing (None) predictions count as wrong, never as
skipped; accuracy is over every gold receipt that has the field.
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from typing import Iterable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract.schema import Receipt, FIELDS
from src.extract.normalize import (
    normalize_text, normalize_amount, normalize_currency, normalize_date,
)


def _norm_value(receipt: Receipt, field_name: str):
    if field_name == "merchant":
        return normalize_text(receipt.merchant)
    if field_name == "date":
        return normalize_date(receipt.date)
    if field_name in ("total", "tax"):
        return normalize_amount(getattr(receipt, field_name))
    if field_name == "currency":
        return normalize_currency(receipt.currency)
    if field_name == "line_items":
        return Counter(
            (normalize_text(li.name), normalize_amount(li.qty), normalize_amount(li.price))
            for li in receipt.line_items
        )
    raise ValueError(field_name)


def _exact_value(receipt: Receipt, field_name: str):
    v = getattr(receipt, field_name)
    if field_name == "line_items":
        return Counter((li.name.strip(), li.qty, li.price) for li in v)
    return v.strip() if isinstance(v, str) else v


def field_scores(gold: Iterable[Receipt], pred: Iterable[Receipt]) -> dict:
    """Return {field: {"exact": float, "normalized": float, "n": int}}.
    Accuracy per field is over receipts where the gold value is present."""
    gold, pred = list(gold), list(pred)
    if len(gold) != len(pred):
        raise ValueError("gold and pred must be aligned, same length")
    out = {}
    for f in FIELDS:
        idx = [i for i, g in enumerate(gold)
               if getattr(g, f) not in (None, [], "")]
        n = len(idx)
        if n == 0:
            out[f] = {"exact": None, "normalized": None, "n": 0}
            continue
        exact = sum(_exact_value(gold[i], f) == _exact_value(pred[i], f) for i in idx)
        norm = sum(_norm_value(gold[i], f) == _norm_value(pred[i], f) for i in idx)
        out[f] = {"exact": exact / n, "normalized": norm / n, "n": n}
    return out
