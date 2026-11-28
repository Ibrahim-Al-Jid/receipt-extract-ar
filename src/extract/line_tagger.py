"""Line-role tagger: sparse multinomial logistic regression (numpy only).

Given a crop's OCR text, predict which receipt field the line belongs to:
merchant / date / total / no / item / other. This is the learned component
of the P1 baseline (OCR then extraction) and the thing the Phase 5
correction loop retrains.

It is intentionally small: a linear model over sparse character n-grams and
word features trains in seconds on one CPU core and exposes calibrated-ish
probabilities via temperature scaling (eval/calibration.py). No GPU, no
pretrained weights, nothing downloaded.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .coru_ocr_adapter import ROLES


def csr_from_dicts(dicts: Sequence[Dict[str, float]],
                   vocab: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[{feature: value}] -> CSR arrays (indptr, indices, data)."""
    indptr = [0]
    indices: List[int] = []
    data: List[float] = []
    for d in dicts:
        for name, val in d.items():
            j = vocab.get(name)
            if j is not None and val != 0.0:
                indices.append(j)
                data.append(float(val))
        indptr.append(len(indices))
    return (np.asarray(indptr, dtype=np.int64),
            np.asarray(indices, dtype=np.int64),
            np.asarray(data, dtype=np.float64))


def _row_of_nnz(indptr: np.ndarray) -> np.ndarray:
    counts = np.diff(indptr)
    return np.repeat(np.arange(len(counts)), counts)


@dataclass
class LineTagger:
    classes: Tuple[str, ...] = ROLES
    vocab: Dict[str, int] = field(default_factory=dict)
    l2: float = 1e-6
    lr: float = 0.2
    epochs: int = 15
    batch_size: int = 64
    seed: int = 0
    W: np.ndarray | None = None   # (D, C)
    b: np.ndarray | None = None   # (C,)

    # ---- training -------------------------------------------------------
    def fit(self, docs: Sequence[Dict[str, float]], labels: Sequence[str],
            vocab: Dict[str, int] | None = None) -> "LineTagger":
        if vocab is not None:
            self.vocab = vocab
        if not self.vocab:
            raise ValueError("vocabulary is empty: build_vocab first")
        y = np.asarray([self.classes.index(l) for l in labels], dtype=np.int64)
        indptr, indices, data = csr_from_dicts(docs, self.vocab)
        D, C = len(self.vocab), len(self.classes)

        rng = np.random.default_rng(self.seed)
        self.W = np.zeros((D, C), dtype=np.float64)
        self.b = np.zeros(C, dtype=np.float64)
        acc_W = np.full((D, C), 1e-8)
        acc_b = np.full(C, 1e-8)

        counts = np.bincount(y, minlength=C).astype(np.float64)
        present = counts > 0
        class_w = np.ones(C)
        class_w[present] = len(y) / (present.sum() * counts[present])

        N = len(docs)
        row_of_orig = _row_of_nnz(indptr)
        for epoch in range(self.epochs):
            order = rng.permutation(N)
            rank = np.empty(N, dtype=np.int64)
            rank[order] = np.arange(N)
            new_row = rank[row_of_orig]
            perm = np.argsort(new_row, kind="stable")
            indices_s, data_s = indices[perm], data[perm]
            row_of = new_row[perm]
            counts_s = np.bincount(row_of, minlength=N)
            indptr_s = np.concatenate([[0], np.cumsum(counts_s)])
            y_s = y[order]
            for start in range(0, N, self.batch_size):
                stop = min(start + self.batch_size, N)
                a, z = indptr_s[start], indptr_s[stop]
                if a == z:
                    continue
                cols = indices_s[a:z]
                vals = data_s[a:z]
                rows = row_of[a:z] - start
                B = stop - start

                Z = np.empty((B, C))
                for c in range(C):
                    Z[:, c] = np.bincount(rows, weights=self.W[cols, c] * vals,
                                          minlength=B)
                Z += self.b[None, :]

                Z -= Z.max(axis=1, keepdims=True)
                E = np.exp(Z)
                P = E / E.sum(axis=1, keepdims=True)
                Y = np.zeros((B, C))
                Y[np.arange(B), y_s[start:stop]] = 1.0
                w = class_w[y_s[start:stop]][:, None]
                dZ = (P - Y) * w / B

                gW = np.zeros_like(self.W)
                for c in range(C):
                    gW[:, c] = np.bincount(cols, weights=dZ[rows, c] * vals,
                                           minlength=D)
                gW += self.l2 * self.W
                gb = dZ.sum(axis=0)

                acc_W += gW * gW
                acc_b += gb * gb
                self.W -= self.lr * gW / np.sqrt(acc_W)
                self.b -= self.lr * gb / np.sqrt(acc_b)
        return self

    # ---- inference ------------------------------------------------------
    def predict_logits(self, docs: Sequence[Dict[str, float]]) -> np.ndarray:
        if self.W is None or self.b is None:
            raise RuntimeError("model is not trained")
        indptr, indices, data = csr_from_dicts(docs, self.vocab)
        row_of = _row_of_nnz(indptr)
        N, C = len(docs), len(self.classes)
        Z = np.zeros((N, C))
        if len(indices):
            for c in range(C):
                Z[:, c] = np.bincount(row_of, weights=self.W[indices, c] * data,
                                      minlength=N)
        Z += self.b[None, :]
        return Z

    def predict_proba(self, docs: Sequence[Dict[str, float]],
                      temperature: float = 1.0) -> np.ndarray:
        Z = self.predict_logits(docs) / float(temperature)
        Z -= Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    # ---- persistence ----------------------------------------------------
    def save(self, path: str, meta: dict | None = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, W=self.W, b=self.b)
        payload = {
            "classes": list(self.classes),
            "vocab": self.vocab,
            "hparams": {"l2": self.l2, "lr": self.lr, "epochs": self.epochs,
                        "batch_size": self.batch_size, "seed": self.seed},
            "meta": meta or {},
        }
        with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "LineTagger":
        with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
            payload = json.load(f)
        arr = np.load(path if path.endswith(".npz") else path + ".npz")
        model = cls(classes=tuple(payload["classes"]), vocab=payload["vocab"])
        for k, v in payload.get("hparams", {}).items():
            setattr(model, k, v)
        model.W, model.b = arr["W"], arr["b"]
        model.meta = payload.get("meta", {})  # type: ignore[attr-defined]
        return model
