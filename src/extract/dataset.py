"""Dataset plumbing for the free path: download, manifests, sampling.

Raw data lives in git-ignored `data/raw/coru/`; manifests in git-ignored
`data/processed/`. Only scripts and this module are committed.
"""
from __future__ import annotations

import json
import os
import random
import urllib.request
from typing import Dict, Iterable, List, Optional, Sequence

from .coru_ocr_adapter import ROLES, Crop, iter_crops
from .fields import SCORABLE_ROLES, gold_value

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(REPO_ROOT, "data", "raw", "coru")
PROC_DIR = os.path.join(REPO_ROOT, "data", "processed")

HF_BASE = "https://huggingface.co/datasets/abdoelsayed/CORU/resolve/main"
SPLITS = ("train", "val", "test")


def zip_path(split: str, raw_dir: str = RAW_DIR) -> str:
    return os.path.join(raw_dir, f"OCR_{split}.zip")


def download_split(split: str, raw_dir: str = RAW_DIR, force: bool = False) -> str:
    """Fetch one OCR-subset zip (~40-180 MB) into the git-ignored raw dir."""
    os.makedirs(raw_dir, exist_ok=True)
    dest = zip_path(split, raw_dir)
    if os.path.exists(dest) and not force:
        return dest
    url = f"{HF_BASE}/OCR/{split}.zip"
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"saved {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)")
    return dest


def _row(crop: Crop) -> dict:
    d = crop.to_dict()
    d["gt_text"] = " ".join(str(t) for t in crop.gt_tokens)
    d["gt_value"] = gold_value(crop.role, crop.gt_tokens) if crop.role in SCORABLE_ROLES else None
    return d


def build_manifest(split: str, raw_dir: str = RAW_DIR,
                   max_per_class: Optional[Dict[str, int]] = None,
                   seed: int = 0) -> List[dict]:
    """Read one split's zip into manifest rows, optionally capping per class."""
    rows = [_row(c) for c in iter_crops(zip_path(split, raw_dir), split)]
    if max_per_class:
        rng = random.Random(seed)
        kept: List[dict] = []
        for role in ROLES:
            group = [r for r in rows if r["role"] == role]
            cap = max_per_class.get(role)
            if cap is not None and len(group) > cap:
                group = rng.sample(group, cap)
            kept.extend(group)
        rows = sorted(kept, key=lambda r: r["id"])
    return rows


def save_jsonl(rows: Iterable[dict], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} rows -> {path}")
    return path


def load_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # a run killed mid-write can leave one partial line; skip it
                continue
    return out


def class_counts(rows: Sequence[dict]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        out[r["role"]] = out.get(r["role"], 0) + 1
    return out
