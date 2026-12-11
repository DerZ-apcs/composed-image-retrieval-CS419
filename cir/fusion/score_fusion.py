"""Score-level fusion of similarity matrices exported by separate pipelines (P1..P4).

Team contract (Quy tac 2): every pipeline exports raw cosine similarities over
the FULL gallery, reference images included. Here we:

  1. align every matrix to one query/gallery order,
  2. Z-score each query row per model (puts models on one scale),
  3. take a weighted sum,
  4. optionally subtract a QB-Norm (inverted softmax) prior built from a
     query bank of TRAIN queries (never test queries),
  5. only then mask the reference image(s) of each query with -inf.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def canonical_id(raw: str) -> str:
    """Strip Codabench-style prefixes: ``cirr:img:dev-1-0-img0`` -> ``dev-1-0-img0``.

    Lets members that wrote CIRR IDs (``12060``) and members that wrote
    Codabench IDs (``cirr:val:q:12060``) be aligned to each other.
    """
    return str(raw).strip().rsplit(":", 1)[-1]


def align_matrix(
    mat: np.ndarray,
    row_ids: Sequence[str],
    col_ids: Sequence[str],
    row_order: Sequence[str],
    col_order: Sequence[str],
) -> np.ndarray:
    """Reorder ``mat`` [len(row_ids), len(col_ids)] to ``row_order`` x ``col_order``.

    IDs are compared after :func:`canonical_id`. Raises if any wanted ID is missing.
    """
    if mat.shape != (len(row_ids), len(col_ids)):
        raise ValueError(
            f"Matrix shape {mat.shape} != ({len(row_ids)}, {len(col_ids)}) from ID lists"
        )
    r_pos = {canonical_id(r): i for i, r in enumerate(row_ids)}
    c_pos = {canonical_id(c): j for j, c in enumerate(col_ids)}
    try:
        ri = np.fromiter((r_pos[canonical_id(r)] for r in row_order), dtype=np.int64)
    except KeyError as e:
        raise KeyError(f"Query ID {e} missing from this member's query_ids") from None
    try:
        ci = np.fromiter((c_pos[canonical_id(c)] for c in col_order), dtype=np.int64)
    except KeyError as e:
        raise KeyError(f"Gallery ID {e} missing from this member's gallery_ids") from None
    if (
        len(ri) == mat.shape[0]
        and len(ci) == mat.shape[1]
        and np.array_equal(ri, np.arange(len(ri)))
        and np.array_equal(ci, np.arange(len(ci)))
    ):
        return np.asarray(mat, dtype=np.float32)
    return np.asarray(mat[np.ix_(ri, ci)], dtype=np.float32)


def align_columns(mat: np.ndarray, col_ids: Sequence[str], col_order: Sequence[str]) -> np.ndarray:
    """Reorder only the columns of ``mat`` (e.g. QB-Norm bank sims whose rows are train queries)."""
    c_pos = {canonical_id(c): j for j, c in enumerate(col_ids)}
    try:
        ci = np.fromiter((c_pos[canonical_id(c)] for c in col_order), dtype=np.int64)
    except KeyError as e:
        raise KeyError(f"Gallery ID {e} missing from bank columns") from None
    return np.asarray(mat[:, ci], dtype=np.float32)


def normalize_member(
    sims: np.ndarray,
    bank_sims: np.ndarray | None = None,
    qbnorm_tau: float = 0.0,
) -> np.ndarray:
    """Z-score one member's [n_query, n_gallery] scores and optionally apply its own QB-Norm.

    QB-Norm is applied per member (each member has its own train-query bank),
    on the Z-scored scale, so the prior is comparable across members before fusion.
    """
    z = zscore_rows(sims)
    if qbnorm_tau and qbnorm_tau > 0:
        if bank_sims is None:
            raise ValueError("qbnorm_tau > 0 needs bank_sims for every member")
        z = z - qbnorm_prior(zscore_rows(bank_sims), qbnorm_tau)[None, :]
    return z


def zscore_rows(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-row standardisation: (s - mean_row) / std_row."""
    m = np.asarray(mat, dtype=np.float32)
    mean = m.mean(axis=1, keepdims=True)
    std = m.std(axis=1, keepdims=True)
    return ((m - mean) / (std + eps)).astype(np.float32)


def weighted_sum(mats: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Return sum_i w_i * mats[i] (all the same shape)."""
    if len(mats) != len(weights) or not mats:
        raise ValueError("mats and weights must be non-empty and the same length")
    out = np.zeros_like(mats[0], dtype=np.float32)
    for m, w in zip(mats, weights):
        if w != 0.0:
            out += np.float32(w) * m
    return out


def qbnorm_prior(bank_sims: np.ndarray, temperature: float, chunk: int = 1024) -> np.ndarray:
    """Inverted-softmax prior per gallery item: logsumexp_b(tau * s_bg) / tau.

    ``bank_sims`` is [n_bank, n_gallery] on the same scale as the scores it
    will be subtracted from (i.e. already Z-scored and fused the same way).
    """
    b = np.asarray(bank_sims, dtype=np.float32)
    tau = float(temperature)
    prior = np.empty(b.shape[1], dtype=np.float32)
    for s in range(0, b.shape[1], chunk):
        logits = tau * b[:, s : s + chunk]
        mx = logits.max(axis=0, keepdims=True)
        lse = mx[0] + np.log(np.exp(logits - mx).sum(axis=0) + 1e-12)
        prior[s : s + chunk] = lse / tau
    return prior


def mask_columns(mat: np.ndarray, cols_per_row: Sequence[Iterable[int]]) -> np.ndarray:
    """Copy of ``mat`` with the given columns of each row set to -inf."""
    out = np.array(mat, dtype=np.float32, copy=True)
    for r, cols in enumerate(cols_per_row):
        cols = [c for c in cols if c >= 0]
        if cols:
            out[r, cols] = -np.inf
    return out


def target_ranks(scores: np.ndarray, target_cols: Sequence[int]) -> np.ndarray:
    """0-based rank of each row's target (number of strictly higher scores); -1 if no target."""
    tc = np.asarray(target_cols, dtype=np.int64)
    ranks = np.full(len(tc), -1, dtype=np.int64)
    valid = np.where(tc >= 0)[0]
    if len(valid):
        t_scores = scores[valid, tc[valid]][:, None]
        ranks[valid] = (scores[valid] > t_scores).sum(axis=1)
    return ranks


def subset_ranks(
    scores: np.ndarray,
    target_cols: Sequence[int],
    subset_cols: Sequence[Sequence[int]],
) -> np.ndarray:
    """Rank of the target inside each query's CIRR subset (img_set minus reference)."""
    ranks = np.full(len(target_cols), -1, dtype=np.int64)
    for r, (t, cols) in enumerate(zip(target_cols, subset_cols)):
        if t < 0 or not cols:
            continue
        sub = scores[r, list(cols)]
        ranks[r] = int((sub > scores[r, t]).sum())
    return ranks


def recall_from_ranks(ranks: np.ndarray, ks: Sequence[int]) -> dict[int, float]:
    valid = ranks[ranks >= 0]
    if len(valid) == 0:
        return {k: float("nan") for k in ks}
    return {k: float((valid < k).mean()) for k in ks}


def metrics_from_ranks(
    t_ranks: np.ndarray,
    s_ranks: np.ndarray | None = None,
    rows: np.ndarray | None = None,
    ks: Sequence[int] = (1, 5, 10, 50),
    subset_ks: Sequence[int] = (1, 2, 3),
) -> dict[str, float]:
    """CIRR metrics from precomputed target / subset ranks, optionally on a subset of query rows."""
    tr = t_ranks if rows is None else t_ranks[rows]
    out: dict[str, float] = {f"R@{k}": v for k, v in recall_from_ranks(tr, ks).items()}
    if s_ranks is not None:
        sr = s_ranks if rows is None else s_ranks[rows]
        out.update({f"Rsub@{k}": v for k, v in recall_from_ranks(sr, subset_ks).items()})
        if "R@5" in out and "Rsub@1" in out:
            out["Avg"] = (out["R@5"] + out["Rsub@1"]) / 2.0
    out["num_queries"] = float(int((tr >= 0).sum()))
    return out


def grouped_folds(groups: Sequence, n_folds: int, seed: int = 0) -> np.ndarray:
    """Fold index per row; rows sharing a group key (e.g. the reference image) stay in one fold."""
    uniq = sorted({str(g) for g in groups})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    fold_of = {uniq[i]: int(rank % n_folds) for rank, i in enumerate(order)}
    return np.array([fold_of[str(g)] for g in groups], dtype=np.int64)


def cirr_metrics(
    scores: np.ndarray,
    target_cols: Sequence[int],
    subset_cols: Sequence[Sequence[int]] | None = None,
    ks: Sequence[int] = (1, 5, 10, 50),
    subset_ks: Sequence[int] = (1, 2, 3),
) -> dict[str, float]:
    """CIRR Recall@K, Recall_subset@K and the usual Avg = (R@5 + Rsub@1) / 2.

    ``scores`` must already have the reference columns masked.
    """
    out: dict[str, float] = {}
    for k, v in recall_from_ranks(target_ranks(scores, target_cols), ks).items():
        out[f"R@{k}"] = v
    if subset_cols is not None:
        sr = subset_ranks(scores, target_cols, subset_cols)
        for k, v in recall_from_ranks(sr, subset_ks).items():
            out[f"Rsub@{k}"] = v
        if "R@5" in out and "Rsub@1" in out:
            out["Avg"] = (out["R@5"] + out["Rsub@1"]) / 2.0
    out["num_queries"] = float(int((np.asarray(target_cols) >= 0).sum()))
    return out


def topk_ids(scores: np.ndarray, gallery_ids: Sequence[str], k: int = 50) -> list[list[str]]:
    """Top-k gallery IDs per row, best first, skipping -inf (masked) entries."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    out: list[list[str]] = []
    for r in range(scores.shape[0]):
        cand = part[r]
        order = cand[np.argsort(-scores[r, cand], kind="stable")]
        out.append([gallery_ids[c] for c in order if np.isfinite(scores[r, c])])
    return out
