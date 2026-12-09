"""Exact vector search over image corpus embeddings with optional hubness normalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class VectorIndex(Protocol):
    """Contract between vector search and the rest of the CIR pipeline."""

    dim: int
    n_rows: int

    def search(
        self,
        q: np.ndarray,
        k: int,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        ...


class NumpyIndex:
    """Exact cosine search over one float32 matrix in RAM (with optional raw norms & hubness prior)."""

    def __init__(
        self,
        mat: np.ndarray,
        image_ids: Sequence[str],
        raw_norms: np.ndarray | None = None,
        hubness_prior: np.ndarray | None = None,
        hubness_weight: float = 0.0,
    ):
        if mat.ndim != 2:
            raise ValueError(f"expected a 2-D matrix, got shape {mat.shape}")
        if len(image_ids) != mat.shape[0]:
            raise ValueError(
                f"image_ids length ({len(image_ids)}) != matrix rows ({mat.shape[0]})"
            )
        self.mat = np.asarray(mat, dtype=np.float32)
        self.image_ids = list(image_ids)
        self.id_to_row = {img_id: idx for idx, img_id in enumerate(self.image_ids)}
        self.n_rows, self.dim = self.mat.shape
        self.raw_norms = (
            np.asarray(raw_norms, dtype=np.float32) if raw_norms is not None else None
        )
        self.hubness_prior = (
            np.asarray(hubness_prior, dtype=np.float32)
            if hubness_prior is not None
            else None
        )
        self.hubness_weight = float(hubness_weight)

    def get_raw_vector(self, row: int) -> np.ndarray:
        """Return un-normalised vector if raw_norms was stored, else unit vector."""
        vec = self.mat[row]
        if self.raw_norms is not None:
            return vec * float(self.raw_norms[row])
        return vec

    def save(self, index_dir: str | Path) -> Path:
        """Persist embeddings, image IDs, and optional raw_norms / hubness_prior."""
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "embeddings.npy", self.mat)
        (out / "image_ids.json").write_text(
            json.dumps(self.image_ids), encoding="utf-8"
        )
        if self.raw_norms is not None:
            np.save(out / "raw_norms.npy", self.raw_norms)
        if self.hubness_prior is not None:
            np.save(out / "hubness_prior.npy", self.hubness_prior)
        return out

    @classmethod
    def load(cls, index_dir: str | Path, hubness_weight: float = 0.0) -> "NumpyIndex":
        """Load a persisted index directory."""
        src = Path(index_dir)
        mat = np.load(src / "embeddings.npy")
        image_ids = json.loads((src / "image_ids.json").read_text(encoding="utf-8"))
        raw_norms = (
            np.load(src / "raw_norms.npy") if (src / "raw_norms.npy").exists() else None
        )
        hubness_prior = (
            np.load(src / "hubness_prior.npy")
            if (src / "hubness_prior.npy").exists()
            else None
        )
        return cls(
            mat=mat,
            image_ids=image_ids,
            raw_norms=raw_norms,
            hubness_prior=hubness_prior,
            hubness_weight=hubness_weight,
        )

    def score_all(self, q: np.ndarray) -> np.ndarray:
        """Compute cosine (optionally hubness-adjusted) scores against all rows."""
        q_arr = np.asarray(q, dtype=self.mat.dtype).reshape(-1)
        if q_arr.shape[0] != self.dim:
            raise ValueError(f"query is {q_arr.shape[0]}-d, index is {self.dim}-d")
        scores = (self.mat @ q_arr).astype(np.float32, copy=False)
        if self.hubness_prior is not None and self.hubness_weight != 0.0:
            scores = scores - self.hubness_weight * self.hubness_prior
        return scores

    def search(
        self,
        q: np.ndarray,
        k: int,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = self.score_all(q)

        n_allowed = self.n_rows
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (self.n_rows,):
                raise ValueError(f"mask is {mask.shape}, need ({self.n_rows},)")
            n_allowed = int(mask.sum())
            if n_allowed == 0:
                return np.empty(0, np.int64), np.empty(0, np.float32)
            scores = np.where(mask, scores, -np.inf)

        k = max(1, min(int(k), n_allowed))
        cand = np.argpartition(-scores, k - 1)[:k]
        order = np.lexsort((cand, -scores[cand]))
        rows = cand[order]
        return rows.astype(np.int64), scores[rows]

    def search_ids(
        self,
        q: np.ndarray,
        k: int,
        exclude_ids: Sequence[str] | None = None,
    ) -> tuple[list[str], np.ndarray]:
        """Search and return image IDs directly, optionally excluding reference IDs."""
        mask: np.ndarray | None = None
        if exclude_ids:
            mask = np.ones(self.n_rows, dtype=bool)
            for img_id in exclude_ids:
                row = self.id_to_row.get(img_id)
                if row is not None:
                    mask[row] = False
        rows, scores = self.search(q, k, mask=mask)
        return [self.image_ids[int(r)] for r in rows], scores
