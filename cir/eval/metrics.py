"""Retrieval evaluation metrics for CS419: mAP@K and Recall@K."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence


DEFAULT_KS: tuple[int, ...] = (1, 5, 10, 25, 50)


def average_precision_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Average Precision@K for a single query."""
    if not relevant_ids or k <= 0:
        return 0.0
    hits = 0
    precisions_sum = 0.0
    for idx, img_id in enumerate(ranked_ids[:k], start=1):
        if img_id in relevant_ids:
            hits += 1
            precisions_sum += hits / idx
    denom = min(len(relevant_ids), k)
    return precisions_sum / denom if denom > 0 else 0.0


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Recall@K (1.0 if any relevant item is in top-K for single-target,
    or fraction of relevant items retrieved for multi-target)."""
    if not relevant_ids or k <= 0:
        return 0.0
    retrieved = set(ranked_ids[:k])
    return len(retrieved & relevant_ids) / len(relevant_ids)


def evaluate_predictions(
    predictions: Mapping[str, Sequence[str]],
    ground_truth: Mapping[str, Iterable[str]],
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, float]:
    """Compute mAP@K and Recall@K across all queries in ``ground_truth``."""
    query_ids = list(ground_truth.keys())
    if not query_ids:
        raise ValueError("ground_truth must not be empty")

    results: dict[str, float] = {}
    for k in ks:
        ap_scores = []
        rec_scores = []
        for qid in query_ids:
            rel = set(ground_truth[qid])
            preds = predictions.get(qid, ())
            ap_scores.append(average_precision_at_k(preds, rel, k))
            rec_scores.append(recall_at_k(preds, rel, k))
        n = len(query_ids)
        results[f"mAP@{k}"] = sum(ap_scores) / n
        results[f"Recall@{k}"] = sum(rec_scores) / n
    return results
