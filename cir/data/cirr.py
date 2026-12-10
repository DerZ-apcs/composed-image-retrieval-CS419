"""CIRR dataset loader (Train, Val, and Public Test1)."""

from __future__ import annotations

import json
from pathlib import Path

from .catalog import CIRQuery, ImageCatalog


def load_cirr_corpus(cirr_root: str | Path, split: str = "val") -> ImageCatalog:
    """Load CIRR image split mapping from ``image_splits/split.rc2.<split>.json``."""
    root = Path(cirr_root)
    split_file = root / "image_splits" / f"split.rc2.{split}.json"
    if not split_file.exists():
        raise FileNotFoundError(f"CIRR split file not found: {split_file}")

    raw: dict[str, str] = json.loads(split_file.read_text(encoding="utf-8"))
    id_to_path = {
        img_id: root / rel_path.lstrip("./")
        for img_id, rel_path in raw.items()
    }
    return ImageCatalog(id_to_path)


def load_cirr_queries(cirr_root: str | Path, split: str = "val") -> list[CIRQuery]:
    """Load CIRR queries from ``captions/cap.rc2.<split>.json``."""
    root = Path(cirr_root)
    cap_file = root / "captions" / f"cap.rc2.{split}.json"
    if not cap_file.exists():
        raise FileNotFoundError(f"CIRR captions file not found: {cap_file}")

    entries: list[dict] = json.loads(cap_file.read_text(encoding="utf-8"))
    queries: list[CIRQuery] = []
    for item in entries:
        target_ids: list[str] = []
        if "target_hard" in item and item["target_hard"]:
            target_ids = [str(item["target_hard"])]
        img_set = item.get("img_set") or {}
        members = [str(m) for m in img_set.get("members", []) if m]
        queries.append(
            CIRQuery(
                query_id=str(item["pairid"]),
                reference_ids=[str(item["reference"])],
                modification_text=str(item["caption"]),
                target_ids=target_ids,
                group_ids=members,
            )
        )
    return queries


def load_cirr_layout(cirr_root: str | Path, split: str = "val") -> dict:
    """Query/gallery order plus reference, target and subset column indices for one CIRR split.

    Used by score-level evaluation and submission: gallery = every image of the split
    (sorted IDs), subset = img_set members minus the reference image(s).
    """
    catalog = load_cirr_corpus(cirr_root, split)
    queries = load_cirr_queries(cirr_root, split)
    gallery = list(catalog.image_ids)
    col = {g: i for i, g in enumerate(gallery)}
    return {
        "query_ids": [q.query_id for q in queries],
        "gallery_ids": gallery,
        "ref_cols": [[col.get(r, -1) for r in q.reference_ids] for q in queries],
        "target_cols": [col.get(q.target_ids[0], -1) if q.target_ids else -1 for q in queries],
        "subset_cols": [
            [col[m] for m in q.group_ids if m in col and m not in q.reference_ids]
            for q in queries
        ],
    }
