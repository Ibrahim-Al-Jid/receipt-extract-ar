"""Result assembly: value metrics, calibration pairs, markdown, plots.

Everything here consumes real run outputs (OCR text, model probabilities,
gold labels) and produces the artefacts the README quotes. No number is
computed anywhere else, and every results file is stamped with the commit
that produced it.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Sequence

from src.extract.fields import SCORABLE_ROLES, values_match
from .calibration import expected_calibration_error, reliability_table
from .metrics import classification_metrics
from .routing import review_curve


def value_metrics(rows: Sequence[dict], pred_roles: Sequence[str],
                  probs, extract_fn: Callable[[str, str], str | None]) -> dict:
    """Field-value accuracy, conditional on the true role and end to end.

    conditional: parser + OCR quality, given that we know which field the crop
    is. e2e: the same, but a misclassified crop counts as a miss, because in
    the real pipeline nothing tells us the true role.
    """
    conditional = {r: {"correct": 0, "n": 0} for r in SCORABLE_ROLES}
    e2e = {r: {"correct": 0, "n": 0} for r in SCORABLE_ROLES}
    pairs: List[tuple] = []

    for i, row in enumerate(rows):
        gold_role = row["role"]
        if gold_role not in SCORABLE_ROLES:
            continue
        gold = row.get("gt_value")
        if gold in (None, ""):
            continue
        text = row.get("ocr_text") or ""
        pred_role = pred_roles[i]
        conf = float(max(probs[i]))

        cond_val = extract_fn(gold_role, text)
        cond_ok = bool(values_match(gold_role, cond_val, gold))
        conditional[gold_role]["n"] += 1
        conditional[gold_role]["correct"] += int(cond_ok)

        e2e_val = extract_fn(pred_role, text) if pred_role == gold_role else None
        e2e_ok = bool(pred_role == gold_role and values_match(gold_role, e2e_val, gold))
        e2e[gold_role]["n"] += 1
        e2e[gold_role]["correct"] += int(e2e_ok)

        pairs.append((conf, e2e_ok))

    def finish(d):
        out = {}
        for role, v in d.items():
            out[role] = {"n": v["n"],
                         "accuracy": (v["correct"] / v["n"]) if v["n"] else None}
        total_n = sum(v["n"] for v in d.values())
        total_c = sum(v["correct"] for v in d.values())
        out["micro"] = {"n": total_n,
                        "accuracy": (total_c / total_n) if total_n else None}
        accs = [v["accuracy"] for v in out.values()
                if v.get("accuracy") is not None and v.get("n")]
        out["macro_over_fields"] = (sum(accs) / len(accs)) if accs else None
        return out

    return {"conditional": finish(conditional), "end_to_end": finish(e2e),
            "pairs": pairs}


def calibration_report(pairs_before, pairs_after, temperature: float) -> dict:
    """ECE + reliability tables before and after temperature scaling."""
    return {
        "temperature": temperature,
        "ece_before": expected_calibration_error(pairs_before),
        "ece_after": expected_calibration_error(pairs_after),
        "reliability_before": reliability_table(pairs_before),
        "reliability_after": reliability_table(pairs_after),
        "n": len(pairs_before),
    }


def _fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render_markdown(results: dict) -> str:
    """Human-readable results table (the same numbers as the JSON)."""
    lines = []
    meta = results.get("meta", {})
    lines.append(f"# Free-path run: {meta.get('label', '')}")
    lines.append("")
    lines.append(f"- commit: `{meta.get('commit', 'unknown')}`")
    lines.append(f"- generated: {meta.get('generated_at', '')}")
    lines.append(f"- hardware: {meta.get('hardware', '')}")
    lines.append(f"- OCR config: `{meta.get('ocr_config', '')}` "
                 f"({meta.get('ocr_engine', '')})")
    lines.append(f"- train crops: {meta.get('n_train', 0)} "
                 f"({meta.get('train_roles', {})})")
    lines.append(f"- dev crops: {meta.get('n_dev', 0)}, "
                 f"test crops: {meta.get('n_test', 0)}")
    lines.append("")

    ocr = results.get("ocr_quality", {})
    if ocr:
        lines.append("## OCR quality (real CORU crops, vs publisher transcription)")
        lines.append("")
        lines.append("| split | crops | CER mean | CER median | clean share "
                     "| CER arabic | CER latin | mean word conf | ms/crop |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for split, v in ocr.items():
            lines.append(
                f"| {split} | {v['n']} | {_fmt(v['cer'])} | "
                f"{_fmt(v.get('cer_median'))} | {_fmt(v.get('clean_share'), 2)} | "
                f"{_fmt(v.get('cer_arabic'))} | {_fmt(v.get('cer_latin'))} | "
                f"{_fmt(v.get('mean_conf'))} | {_fmt(v.get('ms_per_crop'), 0)} |")
        lines.append("")

    for name, block in results.get("role_classification", {}).items():
        m = block["test"]
        lines.append(f"## Line-role classification on test ({name})")
        lines.append("")
        lines.append(f"accuracy {_fmt(m['accuracy'])} | macro-F1 "
                     f"{_fmt(m['macro_f1'])} | n={m['n']}")
        lines.append("")
        lines.append("| role | precision | recall | F1 | support |")
        lines.append("|---|---|---|---|---|")
        for role, v in m["per_class"].items():
            lines.append(f"| {role} | {_fmt(v['precision'])} | {_fmt(v['recall'])} | "
                         f"{_fmt(v['f1'])} | {v['support']} |")
        lines.append("")

    for name, block in results.get("field_values", {}).items():
        block = block.get("test", block)
        cond = block["conditional"]
        e2e = block["end_to_end"]
        lines.append(f"## Field values on test ({name})")
        lines.append("")
        lines.append("| field | n | accuracy given true role | end-to-end accuracy |")
        lines.append("|---|---|---|---|")
        for role in SCORABLE_ROLES:
            c, e = cond.get(role, {}), e2e.get(role, {})
            lines.append(f"| {role} | {c.get('n', 0)} | {_fmt(c.get('accuracy'))} | "
                         f"{_fmt(e.get('accuracy'))} |")
        lines.append(f"| **micro** | {cond['micro']['n']} | "
                     f"**{_fmt(cond['micro']['accuracy'])}** | "
                     f"**{_fmt(e2e['micro']['accuracy'])}** |")
        lines.append("")

    cal = results.get("calibration", {})
    if cal:
        lines.append("## Calibration (test, value-level confidence)")
        lines.append("")
        lines.append(f"- temperature fitted on dev: {cal['temperature']}")
        lines.append(f"- ECE before: {_fmt(cal['ece_before'])}")
        lines.append(f"- ECE after:  {_fmt(cal['ece_after'])}")
        lines.append(f"- pairs: {cal['n']}")
        lines.append("")
        lines.append("| confidence bin | mean conf | accuracy | n |")
        lines.append("|---|---|---|---|")
        for b in cal["reliability_after"]:
            lines.append(f"| {b['bin']} | {_fmt(b['mean_confidence'])} | "
                         f"{_fmt(b['accuracy'])} | {b['n']} |")
        lines.append("")

    routing = results.get("routing", {})
    if routing:
        lines.append("## Review-effort curve (test)")
        lines.append("")
        lines.append("| threshold | auto-accept accuracy | auto-accept share | n accepted |")
        lines.append("|---|---|---|---|")
        for p in routing["curve"]:
            lines.append(f"| {p['threshold']} | {_fmt(p['auto_accept_accuracy'])} | "
                         f"{_fmt(p['auto_accept_fraction'])} | {p['n_accepted']} |")
        lines.append("")
        if routing.get("operating_points"):
            lines.append("| review share | auto-accept accuracy |")
            lines.append("|---|---|")
            for op in routing["operating_points"]:
                lines.append(f"| {op['review_fraction']} | "
                             f"{_fmt(op['auto_accept_accuracy'])} |")
            lines.append("")

    corr = results.get("correction_loop")
    if corr:
        lines.append("## Correction loop (Phase 5, SIMULATION of human corrections)")
        lines.append("")
        lines.append(f"- corrected crops added: {corr['n_corrected']} "
                     f"({corr['fraction']:.0%} of dev, lowest confidence first)")
        lines.append(f"- test value accuracy before: {_fmt(corr['before'])}")
        lines.append(f"- test value accuracy after:  {_fmt(corr['after'])}")
        lines.append(f"- delta: {corr['delta']:+.4f}")
        lines.append("")

    limits = results.get("limits", [])
    if limits:
        lines.append("## Limits")
        lines.append("")
        for l in limits:
            lines.append(f"- {l}")
        lines.append("")
    return "\n".join(lines)


def plot_reliability(pairs_before, pairs_after, path: str,
                     title: str = "Reliability (test)") -> str | None:
    """Reliability diagram. Returns the path, or None if matplotlib is absent."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="perfect")
    for pairs, label, color in ((pairs_before, "before", "tab:red"),
                                (pairs_after, "after", "tab:blue")):
        table = reliability_table(pairs)
        xs = [b["mean_confidence"] for b in table]
        ys = [b["accuracy"] for b in table]
        ax.plot(xs, ys, "o-", color=color, label=label, linewidth=1.2, markersize=4)
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_routing(curve: Sequence[dict], path: str,
                 title: str = "Accuracy vs review effort (test)") -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    xs = [p["review_fraction"] for p in curve]
    ys = [p["auto_accept_accuracy"] if p["auto_accept_accuracy"] is not None else float("nan")
          for p in curve]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(xs, ys, "o-", color="tab:green", markersize=3, linewidth=1.2)
    ax.set_xlabel("share of fields sent to review")
    ax.set_ylabel("accuracy of auto-accepted fields")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
