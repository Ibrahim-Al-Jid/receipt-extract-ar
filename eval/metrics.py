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
    if field_name == "receipt_no":
        import re as _re
        v = receipt.receipt_no
        return _re.sub(r"\D", "", str(v)).lstrip("0") if v not in (None, "") else None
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


# ---- text and classification metrics used by the free-path run ----------

def _levenshtein(a, b) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_error_rate(pred: str, gold: str) -> float:
    gold = gold or ""
    if not gold:
        return 0.0 if not pred else 1.0
    return _levenshtein(pred or "", gold) / len(gold)


def word_error_rate(pred: str, gold: str) -> float:
    p, g = (pred or "").split(), (gold or "").split()
    if not g:
        return 0.0 if not p else 1.0
    return _levenshtein(p, g) / len(g)


def classification_metrics(gold, pred, classes) -> dict:
    """Accuracy, macro-F1 and per-class precision/recall/F1."""
    gold, pred = list(gold), list(pred)
    n = len(gold)
    per_class = {}
    for c in classes:
        tp = sum(1 for g, p in zip(gold, pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, pred) if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    acc = sum(1 for g, p in zip(gold, pred) if g == p) / n if n else 0.0
    macro_f1 = (sum(v["f1"] for v in per_class.values()) / len(per_class)
                if per_class else 0.0)
    return {"accuracy": acc, "macro_f1": macro_f1, "n": n, "per_class": per_class}
