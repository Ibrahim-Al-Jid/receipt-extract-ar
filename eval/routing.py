"""Abstain-and-ask routing analysis (Phase 4 scaffolding).

Given (confidence, correct) pairs, sweep an acceptance threshold and report
the full curve: accuracy of auto-accepted fields vs. the fraction sent to
human review. A curve, never a single cherry-picked point (PLAN Phase 4).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

Pair = Tuple[float, bool]


def review_curve(pairs: Sequence[Pair], steps: int = 21) -> List[dict]:
    """Thresholds from 0 to 1 inclusive. At threshold t, fields with
    confidence >= t are auto-accepted, the rest go to review."""
    if not pairs:
        raise ValueError("no pairs")
    curve = []
    for k in range(steps):
        t = k / (steps - 1)
        accepted = [(c, ok) for c, ok in pairs if c >= t]
        reviewed = len(pairs) - len(accepted)
        curve.append({
            "threshold": round(t, 4),
            "auto_accept_accuracy": (
                sum(ok for _, ok in accepted) / len(accepted) if accepted else None
            ),
            "auto_accept_fraction": len(accepted) / len(pairs),
            "review_fraction": reviewed / len(pairs),
            "n_accepted": len(accepted),
        })
    return curve


def operating_point(pairs: Sequence[Pair], review_fraction: float) -> dict:
    """Accuracy of the auto-accepted fields when exactly `review_fraction` of
    the fields (lowest confidence first) go to a human."""
    if not pairs:
        raise ValueError("no pairs")
    ordered = sorted(pairs, key=lambda p: -p[0])
    keep = max(0, int(round(len(ordered) * (1.0 - review_fraction))))
    accepted = ordered[:keep]
    return {
        "review_fraction": review_fraction,
        "auto_accept_fraction": keep / len(ordered),
        "auto_accept_accuracy": (sum(ok for _, ok in accepted) / keep) if keep else None,
        "n_accepted": keep,
    }
