"""Generic CIR triplet loader (MagicBrush, InstructPix2Pix, LaSCo exports).

Every triplet file is a JSON list of objects such as::

    {"reference": "images/src_00000.jpg", "caption": "change the table for a dog",
     "target": "images/tgt_00000.jpg", "source_dataset": "magicbrush"}

Paths are relative to the dataset root. Image IDs are namespaced as
``<name>:<relative path>`` so several datasets can share one feature cache
without ID collisions.
"""

from __future__ import annotations

import json
from pathlib import Path
import random

from .catalog import CIRQuery, ImageCatalog


def _parse_triplet_entry(item: dict) -> tuple[str, str, str] | None:
    """Extract (ref_rel, caption, tgt_rel) from generic triplet or official LaSCo JSON."""
    if "reference" in item and "target" in item:
        ref_rel = str(item["reference"]).lstrip("./")
        tgt_rel = str(item["target"]).lstrip("./")
        caption = str(item.get("caption", ""))
        return ref_rel, caption, tgt_rel
    if "query-image" in item and "target-image" in item:
        q_img = item["query-image"]
        t_img = item["target-image"]
        ref_rel = str(q_img[1] if isinstance(q_img, (list, tuple)) else q_img).lstrip("./")
        tgt_rel = str(t_img[1] if isinstance(t_img, (list, tuple)) else t_img).lstrip("./")
        caption = str(item.get("query-text", item.get("caption", "")))
        return ref_rel, caption, tgt_rel
    return None


def load_triplet_dataset(
    root: str | Path,
    ann_file: str,
    name: str,
    limit: int | None = None,
    seed: int = 42,
    check_files: bool = False,
) -> tuple[ImageCatalog, list[CIRQuery]]:
    """Load one triplet dataset as (catalog of referenced images, queries).

    Supports both the team's generic triplet JSON schema
    (``reference`` / ``caption`` / ``target``) and the official LaSCo JSON
    schema (``query-image`` / ``query-text`` / ``target-image``).

    ``limit`` keeps a reproducible random subset of triplets (e.g. 50K of LaSCo
    or 25K of InstructPix2Pix). When ``check_files=True``, missing image files
    are skipped *before* reaching ``limit`` so the returned dataset still hits
    the requested size whenever enough valid pairs exist.
    """
    base = Path(root)
    ann_path = base / ann_file
    if not ann_path.exists():
        raise FileNotFoundError(f"Triplet annotation file not found: {ann_path}")

    entries = json.loads(ann_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{ann_path} must contain a JSON list of triplets")

    indices = list(range(len(entries)))
    if limit is not None and 0 < limit < len(entries):
        rng = random.Random(seed)
        if check_files:
            rng.shuffle(indices)
        else:
            indices = sorted(rng.sample(indices, limit))

    id_to_path: dict[str, Path] = {}
    queries: list[CIRQuery] = []
    for i in indices:
        parsed = _parse_triplet_entry(entries[i])
        if parsed is None:
            continue
        ref_rel, caption, tgt_rel = parsed
        ref_path, tgt_path = base / ref_rel, base / tgt_rel
        if check_files and not (ref_path.exists() and tgt_path.exists()):
            continue
        ref_id, tgt_id = f"{name}:{ref_rel}", f"{name}:{tgt_rel}"
        id_to_path[ref_id] = ref_path
        id_to_path[tgt_id] = tgt_path
        queries.append(
            CIRQuery(
                query_id=f"{name}:{i}",
                reference_ids=[ref_id],
                modification_text=caption,
                target_ids=[tgt_id],
            )
        )
        if limit is not None and len(queries) >= limit:
            break
    return ImageCatalog(id_to_path), queries
