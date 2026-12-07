"""Base definitions for BLIP‑2 image‑text matching reranker.

The implementation follows the design outlined in the task description.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, List, Dict, Any

import numpy as np


@dataclass(frozen=True)
class RerankCandidate:
    """Single candidate for reranking.

    Attributes:
        candidate_idx: int – position of this candidate within the list passed
            to ``rerank()`` (0‑based). *Not* a vector‑index row id — callers
            build this list from an arbitrary slice of first‑stage results, so
            there is no vector‑index row id to carry here. Renamed from the
            original ``row_id``: the old name implied an index row id it
            never held, and the caller (``server/main.py``) already only
            ever used it to look candidates back up by their position in
            its own local list.
        image_path: Path – absolute path to the keyframe image file.
        retrieval_score: float – original first‑stage score.
        retrieval_rank: int – 1‑based rank in the first‑stage results.
        metadata: object – arbitrary metadata (the original FrameMeta).
    """
    candidate_idx: int
    image_path: Path
    retrieval_score: float
    retrieval_rank: int
    metadata: Any


@dataclass
class RerankResult:
    """Result of a reranking operation.

    rows: np.ndarray – ordered ``candidate_idx`` values after reranking (the
        name ``rows`` is kept for API compatibility with existing callers;
        these are RerankCandidate.candidate_idx values, not vector-index rows).
    scores: np.ndarray – BLIP‑2 scores aligned with ``rows``.
    details: dict[int, dict[str, Any]] – per‑candidate additional info, keyed
        by candidate_idx.
    selected_metadata: dict[int, Any] – mapping candidate_idx → metadata for
        the final response.
    score_kind: str – description of the score unit.
    mode: str – which BLIP‑2 head produced the score, "itc" or "itm".
    backend: str – which backend module was used.
    model_name: str – checkpoint identifier.
    latency_ms: float – inference latency (excluding model load).
    effective_batch_size: int – batch size actually used.
    warnings: List[str] = field(default_factory=list)
    """
    rows: np.ndarray
    scores: np.ndarray
    details: Dict[int, Dict[str, Any]]
    selected_metadata: Dict[int, Any]
    score_kind: str
    mode: str
    backend: str
    model_name: str
    latency_ms: float
    effective_batch_size: int
    warnings: List[str] = field(default_factory=list)


class ImageTextReranker(Protocol):
    @property
    def loaded(self) -> bool:
        ...

    def load(self) -> "ImageTextReranker":
        ...

    def status(self) -> dict[str, Any]:
        ...

    def rerank(
        self,
        query: str,
        candidates: List[RerankCandidate],
        top_k: int,
    ) -> RerankResult:
        ...
