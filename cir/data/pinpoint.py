"""PinPoint dataset loader (inference-only; NEVER train on PinPoint)."""

from __future__ import annotations

import json
from pathlib import Path

from .catalog import CIRQuery, ImageCatalog


def load_pinpoint_corpus(pinpoint_root: str | Path) -> ImageCatalog:
    """Load PinPoint corpus from ``index_signatures.txt``, ``corpus.json``, or image dir."""
    root = Path(pinpoint_root)
    sig_file = root / "index_signatures.txt"
    if sig_file.exists():
        img_dir = root / "images"
        sigs = [
            line.strip()
            for line in sig_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and (img_dir / f"{line.strip()}.jpg").exists()
        ]
        return ImageCatalog({sig: img_dir / f"{sig}.jpg" for sig in sigs})

    for fname in ("corpus.json", "images.json"):
        candidate = root / fname
        if candidate.exists():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return ImageCatalog({k: root / str(v).lstrip("./") for k, v in raw.items()})
    img_dir = root / "images" if (root / "images").is_dir() else root
    return ImageCatalog.from_directory(img_dir)


def _parse_refs(raw_refs) -> list[str]:
    if raw_refs is None:
        return []
    if isinstance(raw_refs, str):
        return [raw_refs]
    return [str(r) for r in list(raw_refs)]


def load_pinpoint_queries(
    pinpoint_root: str | Path,
    queries_file: str | Path | None = None,
) -> list[CIRQuery]:
    """Load PinPoint queries from ``pinpoint_licensed.parquet`` or JSON/JSONL."""
    root = Path(pinpoint_root)
    q_path = Path(queries_file) if queries_file else None
    if q_path is None:
        for fname in (
            "pinpoint_licensed.parquet",
            "queries.jsonl",
            "queries.json",
            "test.jsonl",
            "test.json",
        ):
            if (root / fname).exists():
                q_path = root / fname
                break
    if q_path is None or not q_path.exists():
        raise FileNotFoundError(f"PinPoint queries file not found under {root}")

    if q_path.suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(q_path)
        queries: list[CIRQuery] = []
        for idx, row in df.iterrows():
            qid = str(row.get("query_id", idx))
            refs = _parse_refs(row.get("query_image_signature"))
            sig2 = row.get("query_image_signature2")
            if sig2 is not None and not pd.isna(sig2):
                s2 = str(sig2).strip()
                if s2 and s2.lower() not in ("none", "null", "nan"):
                    refs.append(s2)
            text = str(row.get("instruction", ""))
            queries.append(
                CIRQuery(
                    query_id=qid,
                    reference_ids=refs,
                    modification_text=text,
                    target_ids=[],
                )
            )
        return queries

    if q_path.suffix == ".jsonl":
        entries = [
            json.loads(line)
            for line in q_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        entries = json.loads(q_path.read_text(encoding="utf-8"))

    queries = []
    for idx, item in enumerate(entries):
        qid = str(item.get("query_id") or item.get("id") or idx)
        refs = _parse_refs(
            item.get("reference_ids")
            or item.get("query_images")
            or item.get("reference_images")
            or item.get("reference")
        )
        text = str(
            item.get("modification_text")
            or item.get("text")
            or item.get("caption")
            or item.get("query")
            or ""
        )
        queries.append(
            CIRQuery(
                query_id=qid,
                reference_ids=refs,
                modification_text=text,
                target_ids=[],
            )
        )
    return queries
