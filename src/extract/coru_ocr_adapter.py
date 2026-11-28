"""CORU / ReceiptSense OCR-subset adapter (real data, line crops).

The dataset ships a per-line OCR subset: cropped line images with the
publisher's transcription, named

    <split>/<receipt-uuid>_<suffix>.jpg
    <split>/<receipt-uuid>_<suffix>.txt      # JSON list of tokens

Suffix is `line_<N>` (an item/body line), `merchant`, `date`, `total`, `no`
(receipt number), or empty (other text, e.g. an address). The suffix is the
human label for what that crop is, which is what the line tagger learns.

Licence: CC-BY-4.0 per the Hugging Face dataset metadata (the card text says
MIT; both are recorded in DATA_LICENSES.md). No images or transcriptions are
committed to this repo; only scripts read them from git-ignored data/raw/.
"""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from typing import Iterator, Optional

ROLES = ("merchant", "date", "total", "no", "item", "other")
ROLE_INDEX = {r: i for i, r in enumerate(ROLES)}

# Suffix -> role. `line_<N>` and the empty suffix are handled in _role_for().
_SUFFIX_ROLE = {
    "merchant": "merchant",
    "date": "date",
    "total": "total",
    "no": "no",
}

_LINE_RE = re.compile(r"^line_(\d+)$")


@dataclass
class Crop:
    id: str                  # "<split>/<uuid>_<suffix>"
    split: str
    receipt_id: str          # "<split>/<uuid>"
    role: str                # one of ROLES
    line_index: Optional[int]
    image_entry: str         # zip entry name
    text_entry: Optional[str]
    gt_tokens: list

    def to_dict(self) -> dict:
        return {
            "id": self.id, "split": self.split, "receipt_id": self.receipt_id,
            "role": self.role, "line_index": self.line_index,
            "image_entry": self.image_entry, "text_entry": self.text_entry,
            "gt_tokens": self.gt_tokens,
        }


def _role_for(suffix: str) -> Optional[str]:
    if suffix == "":
        return "other"
    if suffix in _SUFFIX_ROLE:
        return _SUFFIX_ROLE[suffix]
    m = _LINE_RE.match(suffix)
    if m:
        return "item"
    return None


def parse_entry(entry: str) -> Optional[tuple[str, str, str, Optional[int]]]:
    """Zip entry -> (split, receipt_id, suffix, line_index) or None."""
    if not entry.lower().endswith(".jpg"):
        return None
    parts = entry.split("/")
    if len(parts) < 2:
        return None
    split = parts[-2]
    base = parts[-1][:-4]
    uuid, _, suffix = base.partition("_")
    if not uuid:
        return None
    line_index = None
    m = _LINE_RE.match(suffix)
    if m:
        line_index = int(m.group(1))
    return split, f"{split}/{uuid}", suffix, line_index


def iter_crops(zip_path: str, split: Optional[str] = None,
               with_text: bool = True) -> Iterator[Crop]:
    """Yield Crop records from one CORU OCR zip (text read from the sibling .txt)."""
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for entry in sorted(names):
            parsed = parse_entry(entry)
            if parsed is None:
                continue
            sp, receipt_id, role_suffix, line_index = parsed
            if split is not None and sp != split:
                continue
            role = _role_for(role_suffix)
            if role is None:
                continue
            text_entry = entry[:-4] + ".txt"
            gt_tokens: list = []
            if with_text and text_entry in names:
                raw = z.read(text_entry).decode("utf-8", "replace")
                try:
                    gt_tokens = json.loads(raw)
                except json.JSONDecodeError:
                    gt_tokens = raw.split()
            yield Crop(
                id=entry[:-4], split=sp, receipt_id=receipt_id, role=role,
                line_index=line_index, image_entry=entry,
                text_entry=text_entry if text_entry in names else None,
                gt_tokens=gt_tokens,
            )


def read_image(zip_path: str, entry: str) -> bytes:
    with zipfile.ZipFile(zip_path) as z:
        return z.read(entry)


def gt_text(tokens) -> str:
    """Publisher transcription as one line of text."""
    return " ".join(str(t) for t in tokens if str(t).strip())


def role_counts(crops) -> dict:
    out: dict = {}
    for c in crops:
        out[c.role] = out.get(c.role, 0) + 1
    return out
