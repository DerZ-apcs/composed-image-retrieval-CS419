"""On-disk cache of frozen-encoder features for one split (written by scripts/p4_extract_features.py).

``<cache>/<split>/``::

    meta.json       {"hf_id", "dim", "split", "num_images", "num_queries", "missing_images"}
    img_ids.json    list[str], row order of img_embs.npy
    img_embs.npy    float16 [n_img, D], L2-normalised
    queries.json    list of {"id", "refs", "text", "targets", "group"}
    txt_embs.npy    float16 [n_query, D], L2-normalised modification-text embeddings
    img_shards/     resumable partial results (deleted once img_embs.npy is written)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np


@dataclass
class SplitFeatures:
    split: str
    img_ids: list[str]
    img_embs: np.ndarray          # float32 [n_img, D]
    queries: list[dict]
    txt_embs: np.ndarray          # float32 [n_query, D]
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id_to_row = {i: r for r, i in enumerate(self.img_ids)}

    def rows(self, ids: list[str]) -> list[int]:
        return [self.id_to_row.get(i, -1) for i in ids]

    def pooled_refs(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean-pooled, re-normalised reference embeddings [n_query, D] + validity mask.

        Implements ``pool_reference_embeddings`` for multi-image queries
        (``reference_image_id_2``) in a vectorised way.
        """
        n, d = len(self.queries), self.img_embs.shape[1]
        out = np.zeros((n, d), dtype=np.float32)
        ok = np.zeros(n, dtype=bool)
        for qi, q in enumerate(self.queries):
            rows = [r for r in self.rows(q["refs"]) if r >= 0]
            if rows:
                v = self.img_embs[rows].mean(axis=0)
                out[qi] = v / max(float(np.linalg.norm(v)), 1e-12)
                ok[qi] = True
        return out, ok

    def target_rows(self) -> np.ndarray:
        """First target row per query (-1 when unknown, e.g. test splits)."""
        return np.array(
            [self.id_to_row.get(q["targets"][0], -1) if q["targets"] else -1 for q in self.queries],
            dtype=np.int64,
        )


def split_dir(cache_dir: str | Path, split: str) -> Path:
    return Path(cache_dir) / split


def is_complete(cache_dir: str | Path, split: str) -> bool:
    d = split_dir(cache_dir, split)
    return all((d / f).exists() for f in ("meta.json", "img_ids.json", "img_embs.npy", "queries.json", "txt_embs.npy"))


def load_split_features(cache_dir: str | Path, split: str) -> SplitFeatures:
    d = split_dir(cache_dir, split)
    if not is_complete(cache_dir, split):
        raise FileNotFoundError(
            f"Feature cache for {split!r} is incomplete in {d}; run scripts/p4_extract_features.py first"
        )
    return SplitFeatures(
        split=split,
        img_ids=json.loads((d / "img_ids.json").read_text(encoding="utf-8")),
        img_embs=np.load(d / "img_embs.npy").astype(np.float32),
        queries=json.loads((d / "queries.json").read_text(encoding="utf-8")),
        txt_embs=np.load(d / "txt_embs.npy").astype(np.float32),
        meta=json.loads((d / "meta.json").read_text(encoding="utf-8")),
    )
