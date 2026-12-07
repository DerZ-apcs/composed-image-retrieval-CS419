"""Weighted reciprocal rank fusion of two ranked row-id lists."""

from __future__ import annotations

import numpy as np

RRF_K = 60
W_VECTOR_DEFAULT = 2.0
W_TEXT_DEFAULT = 1.0


def weighted_rrf(rankings: "list[tuple[np.ndarray, float] | tuple[np.ndarray, np.ndarray, float] | tuple[np.ndarray, np.ndarray, np.ndarray, float]]",
                 k: int, rrf_k: int = RRF_K) -> tuple[np.ndarray, np.ndarray]:
    """Fuse ranked row-id lists into (rows [k], scores [k]), best first.

    Each entry in `rankings` is either:
      - (rows, weight) -- the original two-tuple form. Rank is implied by
        position in `rows` (1-indexed), i.e. the standard case where a
        branch's own row-level ranking IS the thing being fused.
      - (rows, ranks, weight) -- P11 addition, for a branch whose ranking is
        borrowed from something coarser than the row itself (the ASR branch:
        every keyframe row of video V is scored using V's video-level ASR
        rank, not a distinct per-row rank). `ranks` is a same-length array of
        1-indexed ranks to use in place of position -- multiple rows may
        share the same rank on purpose (every row of the same video does).
      - (rows, ranks, gains, weight) -- keyframe-local evidence. ``gains``
        scales each row's reciprocal-rank contribution independently; the
        temporal ASR branch uses this so evidence fades outside its segment.

    Backward compatible: every existing two-tuple caller is unaffected.
    """
    acc: dict[int, float] = {}
    for entry in rankings:
        if len(entry) == 2:
            rows, weight = entry
            ranks = None
        elif len(entry) == 3:
            rows, ranks, weight = entry
            gains = None
        else:
            rows, ranks, gains, weight = entry
        if weight == 0:
            continue
        rows_list = np.asarray(rows).tolist()
        if ranks is None:
            for rank, row in enumerate(rows_list, start=1):
                acc[row] = acc.get(row, 0.0) + weight / (rrf_k + rank)
        elif gains is None:
            ranks_list = np.asarray(ranks).tolist()
            if len(ranks_list) != len(rows_list):
                raise ValueError(
                    f"rows ({len(rows_list)}) and ranks ({len(ranks_list)}) "
                    "must be the same length")
            for row, rank in zip(rows_list, ranks_list):
                acc[row] = acc.get(row, 0.0) + weight / (rrf_k + rank)
        else:
            ranks_list = np.asarray(ranks).tolist()
            gains_list = np.asarray(gains).tolist()
            if len(ranks_list) != len(rows_list) or len(gains_list) != len(rows_list):
                raise ValueError("rows, ranks and gains must be the same length")
            for row, rank, gain in zip(rows_list, ranks_list, gains_list):
                acc[row] = acc.get(row, 0.0) + weight * gain / (rrf_k + rank)

    if not acc:
        return np.empty(0, np.int64), np.empty(0, np.float32)

    rows = np.fromiter(acc.keys(), dtype=np.int64, count=len(acc))
    scores = np.fromiter(acc.values(), dtype=np.float32, count=len(acc))
    # Ties break towards the lower row id.
    order = np.lexsort((rows, -scores))[:max(1, int(k))]
    return rows[order], scores[order]


def fuse_vector_text(vector_rows: np.ndarray, text_rows: np.ndarray,
                     k: int,
                     w_vector: float = W_VECTOR_DEFAULT,
                     w_text: float = W_TEXT_DEFAULT,
                     rrf_k: int = RRF_K) -> tuple[np.ndarray, np.ndarray, dict]:
    """The two-branch case. Third value maps row id -> {"v": rank, "t": rank}."""
    rows, scores = weighted_rrf([(vector_rows, w_vector), (text_rows, w_text)],
                                k=k, rrf_k=rrf_k)
    v_rank = {int(r): i + 1 for i, r in enumerate(np.asarray(vector_rows).tolist())}
    t_rank = {int(r): i + 1 for i, r in enumerate(np.asarray(text_rows).tolist())}
    provenance = {int(r): {"v": v_rank.get(int(r)), "t": t_rank.get(int(r))}
                  for r in rows.tolist()}
    return rows, scores, provenance


def fusion_depth(top_k: int, floor: int = 200) -> int:
    """How deep to pull each branch before fusing."""
    return max(int(top_k) * 2, floor)
