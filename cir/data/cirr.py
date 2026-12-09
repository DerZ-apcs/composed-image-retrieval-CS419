"""CIRR loaders (annotations from github.com/Cuberick-Orion/CIRR, images from NLVR2).

Expected layout::

    <root>/image_splits/split.rc2.{train,val,test1}.json   # image_id -> "./dev/x.png"
    <root>/captions/cap.rc2.{train,val,test1}.json
    <root>/{train,dev,test1}/...                             # NLVR2 raw images
"""

from __future__ import annotations

import json
from pathlib import Path

from .types import CIRQuery, ImageCatalog

CIRR_SPLITS = ("train", "val", "test1")
_ALIASES = {"dev": "val", "test": "test1"}


def _norm_split(split: str) -> str:
    s = _ALIASES.get(split, split)
    if s not in CIRR_SPLITS:
        raise ValueError(f"Unknown CIRR split {split!r} (expected one of {CIRR_SPLITS})")
    return s


def load_cirr_corpus(root: str | Path, split: str = "val") -> ImageCatalog:
    """Gallery of a CIRR split, in the order given by the split file."""
    root = Path(root)
    split = _norm_split(split)
    mapping = json.loads(
        (root / "image_splits" / f"split.rc2.{split}.json").read_text(encoding="utf-8")
    )
    return ImageCatalog({img_id: root / rel for img_id, rel in mapping.items()})


def load_cirr_queries(root: str | Path, split: str = "val") -> list[CIRQuery]:
    """Queries of a CIRR split. ``target_ids`` is empty on test1."""
    root = Path(root)
    split = _norm_split(split)
    items = json.loads(
        (root / "captions" / f"cap.rc2.{split}.json").read_text(encoding="utf-8")
    )
    queries: list[CIRQuery] = []
    for it in items:
        target = it.get("target_hard")
        members = (it.get("img_set") or {}).get("members", [])
        queries.append(
            CIRQuery(
                query_id=str(it["pairid"]),
                reference_ids=[str(it["reference"])],
                modification_text=str(it["caption"]).strip(),
                target_ids=[str(target)] if target else [],
                subset_ids=[str(m) for m in members],
            )
        )
    return queries
