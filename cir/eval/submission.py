"""Codabench submission formatting, CSV+ZIP packaging, and strict validation."""

from __future__ import annotations

import ast
import csv
import io
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence
import zipfile

MAX_SUBMISSION_K = 50


def normalize_ranked_ids(
    ranked_ids: Sequence[str],
    top_k: int = MAX_SUBMISSION_K,
    allowed_ids: set[str] | None = None,
    allow_empty: bool = False,
) -> list[str]:
    """Deduplicate while preserving descending priority order and clamp to [0..50]."""
    min_k = 0 if allow_empty else 1
    if not (min_k <= top_k <= MAX_SUBMISSION_K):
        raise ValueError(f"top_k must be in [{min_k}, {MAX_SUBMISSION_K}], got {top_k}")
    seen: set[str] = set()
    cleaned: list[str] = []
    for img_id in ranked_ids:
        sid = str(img_id).strip()
        if not sid or sid in seen:
            continue
        if allowed_ids is not None and sid not in allowed_ids:
            continue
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
    """Export predictions to JSON, JSONL, or CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".csv":
        return export_codabench_submission(
            predictions=predictions,
            query_order=list(predictions.keys()),
            csv_path=out,
            zip_path=None,
            top_k=top_k,
        )[0]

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


def export_codabench_submission(
    predictions: Mapping[str, Sequence[str]],
    query_order: Sequence[str],
    csv_path: str | Path,
    zip_path: str | Path | None = None,
    allowed_gallery_ids: Iterable[str] | None = None,
    top_k: int = MAX_SUBMISSION_K,
) -> tuple[Path, Path | None]:
    """Write UTF-8 ``submission.csv`` (header ``input_id,image_ids``) and optional root ZIP.

    Format specification:
      - UTF-8 CSV with exact header ``input_id,image_ids``
      - One row per query in ``query_order``
      - 0-50 gallery image IDs in one list, best match first; ``[]`` if empty
      - ZIP archive with ``submission.csv`` at its root
    """
    allowed = set(allowed_gallery_ids) if allowed_gallery_ids is not None else None
    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)

    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["input_id", "image_ids"])
        for qid in query_order:
            raw_ids = predictions.get(qid, ())
            cleaned = normalize_ranked_ids(
                raw_ids,
                top_k=top_k,
                allowed_ids=allowed,
                allow_empty=True,
            )
            list_str = "[]" if not cleaned else json.dumps(cleaned, ensure_ascii=False)
            writer.writerow([qid, list_str])

    zip_out: Path | None = None
    if zip_path is not None:
        zip_out = Path(zip_path)
        zip_out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_out, arcname="submission.csv")
        validate_codabench_zip(
            zip_out,
            expected_query_ids=query_order,
            allowed_gallery_ids=allowed,
        )

    return csv_out, zip_out


def validate_codabench_zip(
    zip_path: str | Path,
    expected_query_ids: Sequence[str],
    allowed_gallery_ids: set[str] | None = None,
) -> dict[str, int]:
    """Strictly verify a Codabench submission ZIP before upload."""
    zp = Path(zip_path)
    with zipfile.ZipFile(zp, mode="r") as zf:
        names = zf.namelist()
        if names != ["submission.csv"]:
            raise ValueError(
                f"ZIP must contain only 'submission.csv' at root, got: {names}"
            )
        raw_bytes = zf.read("submission.csv")

    text = raw_bytes.decode("utf-8")
    first_line = text.splitlines()[0] if text else ""
    if first_line != "input_id,image_ids":
        raise ValueError(f"Exact header 'input_id,image_ids' required, got {first_line!r}")

    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    assert header == ["input_id", "image_ids"]

    seen_qids: list[str] = []
    non_empty = 0
    total_preds = 0
    for row_num, row in enumerate(reader, start=2):
        if len(row) != 2:
            raise ValueError(f"Row {row_num} must have 2 columns, got {len(row)}")
        qid, raw_list = row
        seen_qids.append(qid)
        parsed_json = json.loads(raw_list)
        parsed_ast = ast.literal_eval(raw_list)
        if parsed_json != parsed_ast or not isinstance(parsed_json, list):
            raise ValueError(f"Row {row_num} list failed JSON/AST parity: {raw_list!r}")
        if not (0 <= len(parsed_json) <= MAX_SUBMISSION_K):
            raise ValueError(f"Row {row_num} has {len(parsed_json)} IDs (max {MAX_SUBMISSION_K})")
        if len(set(parsed_json)) != len(parsed_json):
            raise ValueError(f"Row {row_num} contains duplicate image IDs")
        if allowed_gallery_ids is not None:
            bad = [x for x in parsed_json if x not in allowed_gallery_ids]
            if bad:
                raise ValueError(f"Row {row_num} has non-gallery IDs: {bad[:3]}")
        if parsed_json:
            non_empty += 1
            total_preds += len(parsed_json)

    if seen_qids != list(expected_query_ids):
        raise ValueError(
            f"Query IDs mismatch: got {len(seen_qids)} rows, expected {len(expected_query_ids)}"
        )

    return {
        "num_queries": len(seen_qids),
        "non_empty_queries": non_empty,
        "avg_list_len": round(total_preds / max(1, len(seen_qids))),
    }
