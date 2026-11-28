"""OCR stage for the P1 baseline (Tesseract, CPU, free path).

The pipeline is: crop image -> optional preprocessing -> Tesseract -> text
plus a mean word confidence. Everything here runs on a single CPU core, so
the free path is fully reproducible without a GPU.

Preprocessing (grayscale, autocontrast, upscale) is a measured choice, not a
guess: `scripts/benchmark_ocr.py` compares variants on real CORU crops and
the numbers land in `results/ocr_variants_<commit>.json`.

Tesseract needs its language data (`ara.traineddata`, `eng.traineddata`) and
its `configs/` directory in one tessdata dir. `scripts/setup_ocr.py`
prepares that directory under git-ignored `data/raw/tessdata/`.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, asdict
from typing import Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_TESSDATA = os.path.join(REPO_ROOT, "data", "raw", "tessdata")
DEFAULT_CACHE = os.path.join(REPO_ROOT, "data", "cache", "ocr")


@dataclass(frozen=True)
class OcrConfig:
    """One OCR configuration. `name` is what gets recorded with results."""

    name: str = "tess_ara_eng_psm7_up2"
    lang: str = "ara+eng"
    psm: int = 7           # treat the crop as a single text line
    upscale: float = 2.0   # 0 disables
    grayscale: bool = True
    autocontrast: bool = True
    rtl_fix: bool = True   # re-order Arabic-dominant lines to annotation order

    def to_dict(self) -> dict:
        return asdict(self)


# Configs measured by scripts/benchmark_ocr.py. Keep names stable: they are
# recorded in results files.
CONFIGS = {
    # default for the free path: no preprocessing (measured better than
    # upscale/autocontrast on CORU crops), both languages, RTL words aligned
    "ara_eng_raw_rtl": OcrConfig(name="ara_eng_raw_rtl", lang="ara+eng",
                                 upscale=0.0, grayscale=False,
                                 autocontrast=False, rtl_fix=True),
    "ara_eng_raw_nofix": OcrConfig(name="ara_eng_raw_nofix", lang="ara+eng",
                                   upscale=0.0, grayscale=False,
                                   autocontrast=False, rtl_fix=False),
    "ara_raw_rtl": OcrConfig(name="ara_raw_rtl", lang="ara", upscale=0.0,
                             grayscale=False, autocontrast=False, rtl_fix=True),
    "eng_raw": OcrConfig(name="eng_raw", lang="eng", upscale=0.0,
                         grayscale=False, autocontrast=False, rtl_fix=True),
    "raw_eng": OcrConfig(name="raw_eng", lang="eng", upscale=0.0,
                         grayscale=False, autocontrast=False, rtl_fix=False),
    "raw_ara_eng": OcrConfig(name="raw_ara_eng", lang="ara+eng", upscale=0.0,
                             grayscale=False, autocontrast=False, rtl_fix=False),
    "prep_eng": OcrConfig(name="prep_eng", lang="eng", rtl_fix=False),
    "prep_ara_eng": OcrConfig(name="prep_ara_eng", lang="ara+eng", rtl_fix=False),
    "prep_ara_eng_psm6": OcrConfig(name="prep_ara_eng_psm6", lang="ara+eng",
                                   psm=6, rtl_fix=True),
}

DEFAULT_CONFIG_NAME = "ara_eng_raw_rtl"


def get_config(name: str) -> OcrConfig:
    try:
        return CONFIGS[name]
    except KeyError:
        raise SystemExit(
            f"unknown OCR config {name!r}; known: {sorted(CONFIGS)}"
        )


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def tesseract_version() -> Optional[str]:
    if not tesseract_available():
        return None
    try:
        out = subprocess.run(["tesseract", "--version"], capture_output=True,
                             text=True, timeout=30).stdout
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def prepare_tessdata(dest: str = DEFAULT_TESSDATA, want_ara: bool = True) -> str:
    """Make sure `dest` holds the language data and configs Tesseract needs.

    Copies `eng.traineddata` and `configs/` from the system install, and
    downloads `ara.traineddata` from tessdata_best if it is missing (network
    required, Apache-2.0 model data, not committed to git).
    """
    os.makedirs(dest, exist_ok=True)

    # system tessdata dir (holds eng.traineddata + configs/)
    sys_dirs = ["/usr/share/tesseract-ocr/4.00/tessdata",
                "/usr/share/tesseract-ocr/5/tessdata",
                "/usr/share/tesseract-ocr/tessdata",
                "/usr/share/tessdata"]
    sys_dir = next((d for d in sys_dirs if os.path.isdir(d)), None)
    if sys_dir:
        for name in ("eng.traineddata", "osd.traineddata"):
            src = os.path.join(sys_dir, name)
            if os.path.exists(src) and not os.path.exists(os.path.join(dest, name)):
                shutil.copy2(src, os.path.join(dest, name))
        if os.path.isdir(os.path.join(sys_dir, "configs")):
            shutil.copytree(os.path.join(sys_dir, "configs"),
                            os.path.join(dest, "configs"), dirs_exist_ok=True)

    if want_ara and not os.path.exists(os.path.join(dest, "ara.traineddata")):
        import urllib.request
        url = ("https://github.com/tesseract-ocr/tessdata_best/raw/main/"
               "ara.traineddata")
        print(f"downloading {url} -> {dest}/ara.traineddata")
        urllib.request.urlretrieve(url, os.path.join(dest, "ara.traineddata"))
    return dest


def _preprocess(img_bytes: bytes, cfg: OcrConfig) -> bytes:
    """Grayscale + autocontrast + upscale. Returns PNG bytes."""
    if not cfg.grayscale and cfg.upscale <= 0:
        return img_bytes
    from PIL import Image, ImageOps
    im = Image.open(io.BytesIO(img_bytes))
    if cfg.grayscale:
        im = im.convert("L")
    if cfg.autocontrast:
        im = ImageOps.autocontrast(im)
    if cfg.upscale > 0:
        w, h = im.size
        im = im.resize((max(1, int(w * cfg.upscale)), max(1, int(h * cfg.upscale))),
                       Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _parse_tsv(tsv: str) -> tuple[str, Optional[float], int]:
    """Tesseract TSV -> (line text, mean word confidence in [0,1], n words)."""
    words, confs = [], []
    lines = tsv.splitlines()
    if not lines:
        return "", None, 0
    for row in lines[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            conf = float(cols[10])
        except ValueError:
            continue
        if conf < 0:
            continue
        words.append(text)
        confs.append(conf)
    if not words:
        return "", None, 0
    return " ".join(words), sum(confs) / len(confs) / 100.0, len(words)


class OcrEngine:
    """Tesseract wrapper with a content-addressed cache.

    The cache key is the sha1 of the raw image bytes plus the config name, so
    re-running the pipeline never re-OCRs the same crop.
    """

    def __init__(self, cfg: OcrConfig, cache_dir: str = DEFAULT_CACHE,
                 tessdata: str = DEFAULT_TESSDATA):
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.tessdata = tessdata
        self._mem: dict = {}

    def _key(self, img_bytes: bytes) -> str:
        h = hashlib.sha1()
        h.update(self.cfg.name.encode())
        h.update(img_bytes)
        return h.hexdigest()

    def _cache_path(self, key: str) -> str:
        return os.path.join(self.cache_dir, key[:2], key + ".json")

    def ocr(self, img_bytes: bytes) -> dict:
        """Return {"text", "conf", "n_words", "ms", "cached"}."""
        key = self._key(img_bytes)
        if key in self._mem:
            return self._mem[key]
        path = self._cache_path(key)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            rec["cached"] = True
            self._mem[key] = rec
            return rec

        if not tesseract_available():
            raise RuntimeError("tesseract binary not found on PATH")

        t0 = time.time()
        png = _preprocess(img_bytes, self.cfg)
        tmpdir = tempfile.mkdtemp(prefix="ocr_")
        try:
            img_path = os.path.join(tmpdir, "crop.png")
            with open(img_path, "wb") as f:
                f.write(png)
            env = dict(os.environ, TESSDATA_PREFIX=self.tessdata)
            base = os.path.join(tmpdir, "out")
            res = subprocess.run(
                ["tesseract", img_path, base, "-l", self.cfg.lang,
                 "--psm", str(self.cfg.psm), "tsv"],
                capture_output=True, text=True, timeout=120, env=env,
            )
            tsv_path = base + ".tsv"
            text, conf, n_words = "", None, 0
            if os.path.exists(tsv_path):
                with open(tsv_path, encoding="utf-8", errors="replace") as f:
                    text, conf, n_words = _parse_tsv(f.read())
            if not os.path.exists(tsv_path) or res.returncode != 0:
                # TSV config unavailable: fall back to plain text output
                res2 = subprocess.run(
                    ["tesseract", img_path, "stdout", "-l", self.cfg.lang,
                     "--psm", str(self.cfg.psm)],
                    capture_output=True, text=True, timeout=120, env=env,
                )
                text = " ".join(res2.stdout.split())
                conf, n_words = None, len(text.split())
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        if self.cfg.rtl_fix:
            from .normalize import align_rtl_words
            text = align_rtl_words(text)
        rec = {"text": text, "conf": conf, "n_words": n_words,
               "ms": int((time.time() - t0) * 1000), "cached": False}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        self._mem[key] = rec
        return rec


def _parse_tsv_lines(tsv: str) -> list:
    """Tesseract TSV -> lines with text, mean confidence and bounding box."""
    words = []
    for row in tsv.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        try:
            level = int(cols[0])
        except ValueError:
            continue
        if level != 5:  # word level
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            conf = float(cols[10])
            box = tuple(int(cols[i]) for i in (6, 7, 8, 9))
        except ValueError:
            continue
        if conf < 0:
            continue
        words.append({"line": (cols[1], cols[2], cols[3], cols[4]),
                      "text": text, "conf": conf / 100.0, "box": box})

    grouped: dict = {}
    for w in words:
        grouped.setdefault(w["line"], []).append(w)
    lines = []
    for key, ws in grouped.items():
        x0 = min(w["box"][0] for w in ws)
        y0 = min(w["box"][1] for w in ws)
        x1 = max(w["box"][0] + w["box"][2] for w in ws)
        y1 = max(w["box"][1] + w["box"][3] for w in ws)
        lines.append({
            "text": " ".join(w["text"] for w in ws),
            "conf": sum(w["conf"] for w in ws) / len(ws),
            "box": [x0, y0, x1 - x0, y1 - y0],
        })
    lines.sort(key=lambda l: (l["box"][1], l["box"][0]))
    return lines


class PageOcrEngine(OcrEngine):
    """Whole-page OCR returning text lines with boxes (psm 6 by default)."""

    def __init__(self, cfg: OcrConfig | None = None, **kw):
        super().__init__(cfg or CONFIGS["prep_ara_eng_psm6"], **kw)

    def ocr_page(self, img_bytes: bytes) -> dict:
        key = "page:" + self._key(img_bytes)
        path = os.path.join(self.cache_dir, key[:2], key + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            rec["cached"] = True
            return rec

        t0 = time.time()
        png = _preprocess(img_bytes, self.cfg)
        tmpdir = tempfile.mkdtemp(prefix="ocrpage_")
        lines: list = []
        try:
            img_path = os.path.join(tmpdir, "page.png")
            with open(img_path, "wb") as f:
                f.write(png)
            env = dict(os.environ, TESSDATA_PREFIX=self.tessdata)
            base = os.path.join(tmpdir, "out")
            subprocess.run(
                ["tesseract", img_path, base, "-l", self.cfg.lang,
                 "--psm", str(self.cfg.psm), "tsv"],
                capture_output=True, text=True, timeout=300, env=env,
            )
            tsv_path = base + ".tsv"
            if os.path.exists(tsv_path):
                with open(tsv_path, encoding="utf-8", errors="replace") as f:
                    lines = _parse_tsv_lines(f.read())
                if self.cfg.rtl_fix:
                    from .normalize import align_rtl_words
                    for line in lines:
                        line["text"] = align_rtl_words(line["text"])
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        rec = {"lines": lines, "n_lines": len(lines),
               "ms": int((time.time() - t0) * 1000), "cached": False}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        return rec


def ocr_manifest(rows, raw_dir: str, engine: OcrEngine, out_path: str,
                 progress_every: int = 200) -> list:
    """OCR a manifest of crop rows, writing results incrementally.

    Resumable: rows whose id is already in `out_path` are skipped, so a long
    CPU run can be stopped and restarted without losing work.
    """
    import zipfile

    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done[rec["id"]] = rec

    todo = [r for r in rows if r["id"] not in done]
    print(f"OCR {len(todo)} crops ({len(done)} cached from previous runs) "
          f"with {engine.cfg.name}")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t0 = time.time()
    written = 0
    handles: dict = {}
    try:
        with open(out_path, "a", encoding="utf-8") as f:
            for i, row in enumerate(todo, 1):
                split = row["split"]
                if split not in handles:
                    handles[split] = zipfile.ZipFile(
                        os.path.join(raw_dir, f"OCR_{split}.zip"))
                img = handles[split].read(row["image_entry"])
                rec = engine.ocr(img)
                out = dict(row)
                out["ocr_text"] = rec["text"]
                out["ocr_conf"] = rec["conf"]
                out["ocr_ms"] = rec["ms"]
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                f.flush()
                done[row["id"]] = out
                written += 1
                if progress_every and i % progress_every == 0:
                    elapsed = time.time() - t0
                    rate = i / elapsed
                    eta = (len(todo) - i) / rate if rate else 0
                    print(f"  {i}/{len(todo)} crops  {rate:.1f}/s  "
                          f"elapsed {elapsed:.0f}s  eta {eta:.0f}s")
    finally:
        for z in handles.values():
            z.close()
    print(f"OCR done: {written} new rows in {time.time() - t0:.0f}s -> {out_path}")
    # return rows for this manifest only, in manifest order (the output file may
    # also hold rows from an earlier run with different sampling caps)
    return [done[r["id"]] for r in rows if r["id"] in done]
