"""Codabench submission formatting and export utilities (0 <= K <= 50).

CS419 format: a UTF-8 ``submission.csv`` with the exact header
``input_id,image_ids``, one row per query, ``image_ids`` a list of up to 50
gallery ids (best first; ``[]`` for an empty ranking). For upload, the CSV is
zipped with ``submission.csv`` at the ZIP root.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Mapping, Sequence
import zipfile

MAX_SUBMISSION_K = 50
SUBMISSION_HEADER = ("input_id", "image_ids")
SUBMISSION_CSV_NAME = "submission.csv"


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


def write_submission_csv(
    predictions: Mapping[str, Sequence[str]],
    output_path: str | Path,
    top_k: int = MAX_SUBMISSION_K,
    query_order: Sequence[str] | None = None,
) -> Path:
    """Write ``input_id,image_ids`` CSV. ``image_ids`` is a JSON list string.

    ``query_order`` (e.g. the input_ids of the phase's queries.csv) fixes the row
    order and guarantees one row per query; queries without predictions get
    ``[]`` (they score zero either way, but the row is present).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    order = list(query_order) if query_order is not None else list(predictions.keys())
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SUBMISSION_HEADER)
        for qid in order:
            ids = normalize_ranked_ids(predictions.get(qid, ()), top_k=top_k)
            writer.writerow([str(qid), json.dumps(ids)])
    return out


def zip_submission(csv_path: str | Path, zip_path: str | Path | None = None) -> Path:
    """Zip the CSV with ``submission.csv`` at the archive root."""
    csv_path = Path(csv_path)
    zip_path = Path(zip_path) if zip_path else csv_path.with_suffix(".zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=SUBMISSION_CSV_NAME)
    return zip_path


def export_submission(
    predictions: Mapping[str, Sequence[str]],
    output_path: str | Path,
    top_k: int = MAX_SUBMISSION_K,
    query_order: Sequence[str] | None = None,
) -> Path:
    """Export predictions by file suffix: .zip (Codabench), .csv, .json or .jsonl."""
    out = Path(output_path)
    if out.suffix == ".zip":
        csv_path = write_submission_csv(
            predictions, out.with_suffix(".csv"), top_k=top_k, query_order=query_order
        )
        return zip_submission(csv_path, out)
    if out.suffix == ".csv":
        return write_submission_csv(predictions, out, top_k=top_k, query_order=query_order)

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
