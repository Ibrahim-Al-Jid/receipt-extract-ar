"""Field values from a line: what the parsers extract, and how values compare.

Two parsers, one per side of the comparison:

- `gold_value(role, tokens)` runs on the publisher's human transcription
  (a token list) to produce the reference value for that crop.
- `extract_value(role, text)` runs on OCR text to produce the prediction.

Using the same parsing rules on both sides is deliberate: it isolates OCR and
role-classification error from "we chose a different notion of total".
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from .normalize import normalize_text, normalize_amount, normalize_date

SCORABLE_ROLES = ("total", "date", "merchant", "no")

_AMOUNT_RE = re.compile(r"\d[\d.,]*\d|\d")
_DIGITS_RE = re.compile(r"\d+")


def amounts(text: str) -> List[Tuple[str, float]]:
    """All numeric tokens in text as (raw, parsed) pairs, in order."""
    out = []
    norm = normalize_text(text)
    for m in _AMOUNT_RE.finditer(norm):
        raw = m.group(0)
        val = normalize_amount(raw)
        if val is None:
            continue
        out.append((raw, val))
    return out


def _pick_total(text: str) -> Optional[float]:
    """Prefer the last number written with decimals, else the last number."""
    cands = amounts(text)
    if not cands:
        return None
    with_dec = [v for raw, v in cands if "." in raw or "," in raw]
    return with_dec[-1] if with_dec else cands[-1][1]


def _pick_receipt_no(text: str) -> Optional[str]:
    norm = normalize_text(text)
    toks = [t for t in _DIGITS_RE.findall(norm)]
    if not toks:
        return None
    # the receipt number is the longest digit run that is not a money amount
    toks = [t for t in toks if len(t) >= 1]
    return max(toks, key=lambda t: (len(t), t))


def _merchant_text(text: str) -> Optional[str]:
    norm = normalize_text(text)
    toks = [t for t in norm.split() if any(ch.isalpha() for ch in t)]
    if not toks:
        return None
    return " ".join(toks)


def extract_value(role: str, text: str) -> Optional[str]:
    """Value string for a role from arbitrary text (OCR output or tokens)."""
    if not text:
        return None
    if role == "total":
        v = _pick_total(text)
        return None if v is None else f"{v:.2f}"
    if role == "date":
        return normalize_date(text)
    if role == "no":
        return _pick_receipt_no(text)
    if role == "merchant":
        return _merchant_text(text)
    return None


def gold_value(role: str, tokens: Sequence[str]) -> Optional[str]:
    return extract_value(role, " ".join(str(t) for t in tokens))


def values_match(role: str, pred: Optional[str], gold: Optional[str]) -> Optional[bool]:
    """True/False, or None when the role has no scorable value."""
    if role not in SCORABLE_ROLES:
        return None
    if gold is None:
        return None
    if pred is None:
        return False
    if role in ("total",):
        p, g = normalize_amount(pred), normalize_amount(gold)
        if p is None or g is None:
            return False
        return abs(p - g) <= max(0.011, abs(g) * 1e-6)
    if role == "date":
        p, g = normalize_date(pred), normalize_date(gold)
        return p is not None and p == g
    if role == "no":
        p = re.sub(r"\D", "", pred).lstrip("0")
        g = re.sub(r"\D", "", gold).lstrip("0")
        return bool(p) and p == g
    if role == "merchant":
        return normalize_text(pred) == normalize_text(gold)
    return None


def merchant_similarity(pred: Optional[str], gold: Optional[str]) -> float:
    """Token Jaccard, for diagnosing near misses in merchant names."""
    if not pred or not gold:
        return 0.0
    p = set(normalize_text(pred).split())
    g = set(normalize_text(gold).split())
    if not p or not g:
        return 0.0
    return len(p & g) / len(p | g)
