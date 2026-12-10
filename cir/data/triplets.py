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


def load_triplet_dataset(
    root: str | Path,
    ann_file: str,
    name: str,
    limit: int | None = None,
    seed: int = 42,
    check_files: bool = False,
) -> tuple[ImageCatalog, list[CIRQuery]]:
    """Load one triplet dataset as (catalog of referenced images, queries).

    ``limit`` keeps a reproducible random subset of triplets (e.g. 25K of the
    50K InstructPix2Pix triplets). ``check_files`` drops triplets whose image
    files are missing, which is slow on network filesystems, so it is off by
    default.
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
        indices = sorted(rng.sample(indices, limit))

    id_to_path: dict[str, Path] = {}
    queries: list[CIRQuery] = []
    for i in indices:
        item = entries[i]
        ref_rel = str(item["reference"]).lstrip("./")
        tgt_rel = str(item["target"]).lstrip("./")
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
                modification_text=str(item.get("caption", "")),
                target_ids=[tgt_id],
            )
        )
    return ImageCatalog(id_to_path), queries
