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
