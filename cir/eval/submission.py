"""Codabench submission formatting and export utilities (1 <= K <= 50)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

MAX_SUBMISSION_K = 50


def normalize_ranked_ids(ranked_ids: Sequence[str], top_k: int = MAX_SUBMISSION_K) -> list[str]:
    """Deduplicate while preserving descending priority order and clamp to [1, 50]."""
    if not (1 <= top_k <= MAX_SUBMISSION_K):
        raise ValueError(f"top_k must be in [1, {MAX_SUBMISSION_K}], got {top_k}")
    seen: set[str] = set()
    cleaned: list[str] = []
    for img_id in ranked_ids:
        sid = str(img_id)
        if sid not in seen:
            seen.add(sid)
            cleaned.append(sid)
            if len(cleaned) >= top_k:
                break
    return cleaned


def export_submission(
    predictions: Mapping[str, Sequence[str]],
    output_path: str | Path,
    top_k: int = MAX_SUBMISSION_K,
) -> Path:
    """Export predictions to JSON or JSONL for Codabench submission."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    formatted = {
        str(qid): normalize_ranked_ids(ids, top_k=top_k)
        for qid, ids in predictions.items()
    }
    if out.suffix == ".jsonl":
        lines = [
            json.dumps({"query_id": qid, "candidates": ids})
            for qid, ids in formatted.items()
        ]
        out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    else:
        out.write_text(json.dumps(formatted, indent=2), encoding="utf-8")
    return out
