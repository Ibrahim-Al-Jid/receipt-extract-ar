"""Rules-only field extractor: the P1 baseline without any learning.

A hand-written scorer over the same text the tagger sees. It exists to
answer the question the project cares about: does a small trained model beat
plain rules on Arabic-English receipt lines, and by how much?

Scores are heuristic, so the probabilities are softmax(score / scale) and are
NOT calibrated; that is measured, not assumed, by the calibration step.
"""
from __future__ import annotations

import math
import re
from typing import Dict, Tuple

from .coru_ocr_adapter import ROLES
from .features import KEYWORDS, _AMOUNT_LIKE, _DATE_LIKE
from .normalize import normalize_text

SCALE = 2.0  # score -> probability temperature for the softmax

def _keyword_hits(norm: str) -> Dict[str, bool]:
    tokens = set(norm.split())
    hits = {}
    for family, terms in KEYWORDS.items():
        hit = False
        for term in terms:
            if " " in term or "." in term:
                if term in norm:
                    hit = True
                    break
            elif term in tokens or (len(term) >= 3 and any(term in t for t in tokens)):
                hit = True
                break
        hits[family] = hit
    return hits


def score_roles(text: str, conf: float | None = None) -> Dict[str, float]:
    norm = normalize_text(text)
    scores = {r: 0.0 for r in ROLES}
    if not norm:
        scores["other"] = 2.0
        return scores

    hits = _keyword_hits(norm)
    digits = sum(ch.isdigit() for ch in norm)
    letters = sum(ch.isalpha() for ch in norm)
    length = len(norm)
    has_amount = bool(_AMOUNT_LIKE.search(norm))
    has_date = bool(_DATE_LIKE.search(norm))

    if has_date:
        scores["date"] += 3.0
    if hits["date"]:
        scores["date"] += 2.0
    if hits["total"]:
        scores["total"] += 3.0
    if has_amount:
        scores["total"] += 1.2
        scores["item"] += 0.8
    if hits["tax"]:
        scores["other"] += 1.0   # CORU has no tax role; keep it out of "total"
        scores["total"] -= 0.5
    if hits["no"]:
        scores["no"] += 2.5
    if hits["currency"]:
        scores["total"] += 0.6
    if hits["item"]:
        scores["item"] += 1.5

    if digits and not has_amount:
        scores["no"] += 0.8
    if digits == 0 and letters >= 3:
        scores["merchant"] += 1.6
        scores["other"] += 0.6
    if length <= 14 and digits == 0:
        scores["merchant"] += 0.6
    if length >= 30:
        scores["item"] += 0.6
        scores["merchant"] += 0.3
    if conf is not None and conf < 0.4:
        scores["other"] += 0.4
    scores["other"] += 0.5
    return scores


def predict(text: str, conf: float | None = None) -> Tuple[str, Dict[str, float]]:
    """Return (best role, probability per role)."""
    scores = score_roles(text, conf)
    m = max(scores.values())
    exps = {r: math.exp((s - m) / SCALE) for r, s in scores.items()}
    z = sum(exps.values())
    probs = {r: v / z for r, v in exps.items()}
    best = max(probs, key=probs.get)
    return best, probs
