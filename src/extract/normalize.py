"""Normalisation for receipt fields (Phase 1).

Handles the Arabic-English realities of Egyptian receipts: Arabic-Indic
digits, tatweel, mixed decimal separators, and common currency spellings.
Normalised values are what the "normalised-match" metric compares; raw
values feed "exact-match".
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

_ARABIC_INDIC = {ord("٠") + i: str(i) for i in range(10)}       # U+0660..U+0669
_EXT_ARABIC_INDIC = {ord("۰") + i: str(i) for i in range(10)}   # U+06F0..U+06F9
_DIGIT_MAP = {**_ARABIC_INDIC, **_EXT_ARABIC_INDIC,
              ord("٫"): ".", ord(","): "."}  # Arabic decimal separator, Arabic comma

_TATWEEL = "ـ"

_CURRENCY_ALIASES = {
    "egp": "EGP", "ج.م": "EGP", "جنيه": "EGP", "جنية": "EGP", "le": "EGP",
    "l.e": "EGP", "£": "EGP", "e£": "EGP",
    "usd": "USD", "$": "USD", "دولار": "USD",
    "eur": "EUR", "€": "EUR", "يورو": "EUR",
    "sar": "SAR", "ريال": "SAR",
    "aed": "AED", "درهم": "AED",
}


def normalize_text(s: Optional[str]) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace(_TATWEEL, "")
    s = s.translate(_DIGIT_MAP)
    return " ".join(s.split()).casefold()


def normalize_amount(v) -> Optional[float]:
    """Parse a number that may use Arabic-Indic digits or ','/'٫' decimals."""
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).translate(_DIGIT_MAP)
    s = re.sub(r"[^\d.\-]", "", s)
    s = re.sub(r"\.(?!\d)", "", s)  # drop dots not followed by a digit (e.g. from "ج.م")
    if s.count(".") > 1:  # thousands separators misread: keep last as decimal
        head, _, tail = s.rpartition(".")
        s = head.replace(".", "") + "." + tail
    try:
        return float(s)
    except ValueError:
        return None


def normalize_currency(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    key = normalize_text(v)
    return _CURRENCY_ALIASES.get(key, key.upper() if key else None)


def normalize_date(v: Optional[str]) -> Optional[str]:
    """Return ISO YYYY-MM-DD, or None if unparseable. Day-first on ambiguity
    (Egyptian convention)."""
    if v is None:
        return None
    s = str(v).translate(_DIGIT_MAP)
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", s)
        if not m:
            return None
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
    if not (1 <= mo <= 12 and 1 <= d <= 31 and 1900 <= y <= 2100):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


_ARABIC_CHAR = re.compile(r"[\u0600-\u06ff]")


def arabic_letter_ratio(s: str) -> float:
    """Share of letters that are Arabic. Used to detect RTL-dominant lines."""
    letters = sum(ch.isalpha() for ch in s)
    if not letters:
        return 0.0
    return sum(1 for ch in s if _ARABIC_CHAR.match(ch)) / letters


def align_rtl_words(text: str, threshold: float = 0.3) -> str:
    """Put an Arabic-dominant line's words back in the annotation's order.

    Tesseract emits Arabic lines in reading (right-to-left) order, while the
    CORU annotations list words in their on-page left-to-right order. For an
    Arabic-dominant line the two differ by a reversal of the word sequence
    (letters inside a word are unaffected), so reversing aligns them. This is
    a measured choice: scripts/benchmark_ocr.py reports CER with and without
    it.
    """
    if arabic_letter_ratio(text) <= threshold:
        return text
    return " ".join(reversed(text.split()))
