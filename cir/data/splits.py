"""Name -> (catalog, queries) resolver shared by the P4 feature, train and export scripts.

Split names:
  cirr_train, cirr_val, cirr_test1   CIRR (image_splits + captions)
  <triplet name>                     any entry of ``triplet_datasets`` in the config
  pinpoint                           PinPoint corpus + queries (inference only)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .catalog import CIRQuery, ImageCatalog
from .cirr import load_cirr_corpus, load_cirr_queries
from .pinpoint import load_pinpoint_corpus, load_pinpoint_queries
from .triplets import load_triplet_dataset

CIRR_SPLITS = {"cirr_train": "train", "cirr_val": "val", "cirr_test1": "test1"}


def load_split(cfg: dict[str, Any], split: str) -> tuple[ImageCatalog, list[CIRQuery]]:
    data = cfg["data"]
    if split in CIRR_SPLITS:
        s = CIRR_SPLITS[split]
        return load_cirr_corpus(data["cirr_root"], s), load_cirr_queries(data["cirr_root"], s)
    if split == "pinpoint":
        root = data["pinpoint_root"]
        return load_pinpoint_corpus(root), load_pinpoint_queries(root)
    tri = (cfg.get("triplet_datasets") or {}).get(split)
    if tri is None:
        raise KeyError(
            f"Unknown split {split!r}; known: {sorted(CIRR_SPLITS) + ['pinpoint'] + sorted(cfg.get('triplet_datasets') or {})}"
        )
    root_key = tri.get("root", f"{split}_root")
    root = data.get(root_key, root_key)
    limit = tri.get("limit")
    return load_triplet_dataset(
        Path(root), tri["ann"], name=split, limit=int(limit) if limit else None
    )
