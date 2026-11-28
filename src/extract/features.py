"""Feature extraction for the line tagger (stdlib only).

A crop's OCR text becomes a sparse bag of named features: character n-grams,
word tokens, keyword flags and coarse shape flags. Names are stable strings
so a vocabulary can be frozen at training time and reused at inference
(unseen names are dropped).

The tagger is deliberately small: a linear model on these features trains in
seconds on a CPU, which is what makes the free path runnable end to end.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List

from .normalize import normalize_text

FEATURE_VERSION = 2

# Arabic-Indic digits are already mapped to ASCII by normalize_text.
_DATE_LIKE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}")
_AMOUNT_LIKE = re.compile(r"\d+[.,]\d{1,3}\b")

# Keyword families: (family, [terms]). Terms are matched against normalised
# text as whole tokens (Arabic terms as substrings, since prefixes/suffixes
# are common).
KEYWORDS = {
    "total": ["total", "tot", "grand", "amount", "due", "net", "payable",
              "اجمالي", "إجمالي", "اجمالى", "إجمالى", "الأجمالى", "الإجمالى",
              "المطلوب", "الصافي", "الصافى", "صافي", "المبلغ", "الاجمالي"],
    "tax": ["tax", "vat", "tva", "ضريبة", "الضريبة", "ضريبه"],
    "date": ["date", "التاريخ", "تاريخ", "time", "الوقت"],
    "no": ["no", "inv", "invoice", "receipt", "bill", "ref", "رقم", "فاتورة",
           "فواتير", "سند", "ايصال", "إيصال"],
    "item": ["qty", "quantity", "price", "الكمية", "الكميه", "السعر", "سعر",
             "قطعة", "قطعه", "عدد"],
    "currency": ["egp", "le", "l.e", "usd", "sar", "aed", "ج.م", "جنيه",
                 "جنية", "ريال", "درهم", "pound"],
}


def _ngrams(text: str, lo: int = 2, hi: int = 4) -> Iterable[str]:
    s = f" {text} "
    for n in range(lo, hi + 1):
        for i in range(len(s) - n + 1):
            yield s[i:i + n]


def featurize(text: str, conf: float | None = None) -> Dict[str, float]:
    """Text (+ optional OCR confidence) -> {feature_name: value}."""
    feats: Dict[str, float] = {}
    norm = normalize_text(text)
    if not norm:
        feats["empty"] = 1.0
        return feats

    for gram in _ngrams(norm):
        feats["c:" + gram] = 1.0
    for tok in norm.split():
        feats["w:" + tok] = 1.0

    tokens = set(norm.split())
    for family, terms in KEYWORDS.items():
        hit = False
        for term in terms:
            if " " in term or "." in term:
                if term in norm:
                    hit = True
                    break
            elif term in tokens:
                hit = True
                break
            elif any(term in tok for tok in tokens if len(term) >= 3):
                hit = True
                break
        if hit:
            feats["k:" + family] = 1.0

    digits = sum(ch.isdigit() for ch in norm)
    arabic = sum("\u0600" <= ch <= "\u06ff" for ch in norm)
    letters = sum(ch.isalpha() for ch in norm)
    length = len(norm)
    feats[f"s:len={min(length // 4, 12)}"] = 1.0
    feats[f"s:digits={min(digits, 8)}"] = 1.0
    feats["s:arabic"] = 1.0 if arabic else 0.0
    feats["s:mostly_arabic"] = 1.0 if length and arabic / length > 0.5 else 0.0
    feats["s:mostly_latin"] = 1.0 if length and (letters - arabic) / length > 0.5 else 0.0
    feats["s:has_digit"] = 1.0 if digits else 0.0
    feats["s:has_decimal"] = 1.0 if _AMOUNT_LIKE.search(norm) else 0.0
    feats["s:has_date"] = 1.0 if _DATE_LIKE.search(norm) else 0.0
    feats["s:only_digits"] = 1.0 if norm.replace(" ", "").replace(".", "").replace(":", "").isdigit() else 0.0
    feats["s:colon"] = 1.0 if ":" in norm else 0.0
    feats["s:short"] = 1.0 if length <= 12 else 0.0
    feats["s:long"] = 1.0 if length >= 40 else 0.0
    feats["s:upper"] = 1.0 if norm.upper() == norm and letters else 0.0
    if conf is not None:
        feats[f"s:conf={min(int(conf * 5), 4)}"] = 1.0
    else:
        feats["s:conf=na"] = 1.0
    return feats


def build_vocab(docs: List[Dict[str, float]], min_count: int = 2,
                max_features: int = 40000) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for d in docs:
        for k in d:
            counts[k] = counts.get(k, 0) + 1
    kept = [(k, c) for k, c in counts.items() if c >= min_count]
    # keep the most frequent features, then order by name for a stable vocab
    kept.sort(key=lambda kv: (-kv[1], kv[0]))
    kept = kept[:max_features]
    names = sorted(k for k, _ in kept)
    return {name: i for i, name in enumerate(names)}
