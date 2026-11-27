"""Calibration metrics and methods (Phase 3 scaffolding, stdlib only).

Inputs are (confidence, correct) pairs per extracted field value - real
pairs come from model runs later; the functions here are tested on
SYNTHETIC pairs only and claim no results.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

Pair = Tuple[float, bool]  # (confidence in [0,1], was the field correct)


def expected_calibration_error(pairs: Sequence[Pair], n_bins: int = 10) -> float:
    """ECE with equal-width bins over [0,1]."""
    if not pairs:
        raise ValueError("no pairs")
    bins: List[List[Pair]] = [[] for _ in range(n_bins)]
    for conf, ok in pairs:
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"confidence out of range: {conf}")
        bins[min(int(conf * n_bins), n_bins - 1)].append((conf, ok))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        acc = sum(ok for _, ok in b) / len(b)
        conf = sum(c for c, _ in b) / len(b)
        ece += (len(b) / len(pairs)) * abs(acc - conf)
    return ece


def reliability_table(pairs: Sequence[Pair], n_bins: int = 10) -> List[dict]:
    """Per-bin (mean confidence, empirical accuracy, count): the data behind
    a reliability plot. Plotting itself needs matplotlib (not stdlib) and is
    done by the reporting step later."""
    bins: List[List[Pair]] = [[] for _ in range(n_bins)]
    for conf, ok in pairs:
        bins[min(int(conf * n_bins), n_bins - 1)].append((conf, ok))
    out = []
    for i, b in enumerate(bins):
        if not b:
            continue
        out.append({
            "bin": f"[{i / n_bins:.1f},{(i + 1) / n_bins:.1f})",
            "mean_confidence": sum(c for c, _ in b) / len(b),
            "accuracy": sum(ok for _, ok in b) / len(b),
            "n": len(b),
        })
    return out


def temperature_scale(logits: Sequence[float], temperature: float) -> List[float]:
    """Softmax with temperature. Confidence calibration for models that
    expose logits; T is fit on a validation split (fitting happens on real
    runs later, stdlib grid search in find_temperature)."""
    import math
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    m = max(logits)
    exps = [math.exp((z - m) / temperature) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def find_temperature(val_logit_rows: Sequence[Sequence[float]],
                     val_correct_idx: Sequence[int],
                     grid: Sequence[float] = tuple(x / 10 for x in range(5, 41))
                     ) -> float:
    """Grid-search T minimising negative log-likelihood on validation data.
    val_logit_rows[i] are the candidate logits for field i;
    val_correct_idx[i] is which candidate was correct."""
    import math
    best_t, best_nll = None, float("inf")
    for t in grid:
        nll = 0.0
        for logits, idx in zip(val_logit_rows, val_correct_idx):
            p = temperature_scale(logits, t)[idx]
            nll -= math.log(max(p, 1e-12))
        if nll < best_nll:
            best_nll, best_t = nll, t
    return best_t
