"""Read/write the team-wide per-pipeline output folder (Quy tac 2).

Layout of ``CIR_Project/outputs/<pipeline>/``::

    sim_cirr_dev.npy            float32 [n_query, n_gallery] raw cosine, full gallery
    sim_cirr_test1.npy          float32, same convention
    query_embs_pinpoint.npy     float16 [n_query, D] composed query embeddings
    gallery_embs_pinpoint.npy   float16 [n_gallery, D]
    query_ids.json              {"cirr_dev": [...], "cirr_test1": [...], "pinpoint": [...]}
    gallery_ids.json            same keys
    metrics_dev.json

Optional (enables QB-Norm in the ensemble):

    sim_qbank_cirr_dev.npy      float16 [n_bank, n_gallery]  TRAIN queries vs dev gallery
    sim_qbank_cirr_test1.npy    float16 [n_bank, n_gallery]
    qbank_embs_pinpoint.npy     float16 [n_bank, D]

``query_ids.json`` / ``gallery_ids.json`` may also be a plain list (older
format): it is then used for whichever split has a matching row count.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SPLIT_ALIASES = {
    "cirr_dev": ("cirr_dev", "dev", "val", "cirr_val"),
    "cirr_test1": ("cirr_test1", "test1"),
    "pinpoint": ("pinpoint",),
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _update_ids(out_dir: Path, fname: str, split: str, ids: Sequence[str]) -> None:
    path = out_dir / fname
    data = _read_json(path)
    if not isinstance(data, dict):
        data = {}
    data[split] = [str(x) for x in ids]
    path.write_text(json.dumps(data), encoding="utf-8")


def save_cirr_split(
    out_dir: str | Path,
    split: str,
    sims: np.ndarray,
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    bank_sims: np.ndarray | None = None,
) -> None:
    """Write ``sim_<split>.npy`` (+ optional QB-Norm bank sims) and update the ID JSONs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if sims.shape != (len(query_ids), len(gallery_ids)):
        raise ValueError(f"sims {sims.shape} vs ids ({len(query_ids)}, {len(gallery_ids)})")
    np.save(out / f"sim_{split}.npy", np.asarray(sims, dtype=np.float32))
    if bank_sims is not None:
        np.save(out / f"sim_qbank_{split}.npy", np.asarray(bank_sims, dtype=np.float16))
    _update_ids(out, "query_ids.json", split, query_ids)
    _update_ids(out, "gallery_ids.json", split, gallery_ids)


def save_pinpoint(
    out_dir: str | Path,
    query_embs: np.ndarray,
    gallery_embs: np.ndarray,
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    bank_embs: np.ndarray | None = None,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "query_embs_pinpoint.npy", np.asarray(query_embs, dtype=np.float16))
    np.save(out / "gallery_embs_pinpoint.npy", np.asarray(gallery_embs, dtype=np.float16))
    if bank_embs is not None:
        np.save(out / "qbank_embs_pinpoint.npy", np.asarray(bank_embs, dtype=np.float16))
    _update_ids(out, "query_ids.json", "pinpoint", query_ids)
    _update_ids(out, "gallery_ids.json", "pinpoint", gallery_ids)


class MemberOutputs:
    """Lazy reader for one pipeline's output folder."""

    def __init__(self, name: str, out_dir: str | Path):
        self.name = name
        self.dir = Path(out_dir)
        if not self.dir.is_dir():
            raise FileNotFoundError(f"[{name}] output folder not found: {self.dir}")
        self._qids = _read_json(self.dir / "query_ids.json")
        self._gids = _read_json(self.dir / "gallery_ids.json")
        if self._qids is None or self._gids is None:
            raise FileNotFoundError(f"[{name}] query_ids.json / gallery_ids.json missing in {self.dir}")

    def _ids(self, data: Any, split: str, n: int, kind: str) -> list[str]:
        if isinstance(data, list):
            if len(data) != n:
                raise ValueError(
                    f"[{self.name}] {kind}_ids.json is a flat list of {len(data)} IDs "
                    f"but {split} has {n}; write a dict keyed by split instead"
                )
            return [str(x) for x in data]
        for key in SPLIT_ALIASES.get(split, (split,)):
            if key in data:
                ids = [str(x) for x in data[key]]
                if len(ids) != n:
                    raise ValueError(f"[{self.name}] {kind}_ids[{key}] has {len(ids)} IDs, matrix has {n}")
                return ids
        raise KeyError(f"[{self.name}] no {kind} IDs for split {split!r} (keys: {list(data)})")

    def has_split(self, split: str) -> bool:
        if split == "pinpoint":
            return (self.dir / "query_embs_pinpoint.npy").exists()
        return (self.dir / f"sim_{split}.npy").exists()

    def cirr_split(self, split: str) -> tuple[np.ndarray, list[str], list[str], np.ndarray | None]:
        """Return (sims, query_ids, gallery_ids, bank_sims or None) for a CIRR split."""
        sims = np.load(self.dir / f"sim_{split}.npy", mmap_mode="r")
        q = self._ids(self._qids, split, sims.shape[0], "query")
        g = self._ids(self._gids, split, sims.shape[1], "gallery")
        bank_path = self.dir / f"sim_qbank_{split}.npy"
        bank = np.load(bank_path).astype(np.float32) if bank_path.exists() else None
        if bank is not None and bank.shape[1] != sims.shape[1]:
            raise ValueError(f"[{self.name}] bank sims {bank.shape} do not match gallery {sims.shape[1]}")
        return np.asarray(sims, dtype=np.float32), q, g, bank

    def pinpoint(self) -> tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray | None]:
        """Return (query_embs, gallery_embs, query_ids, gallery_ids, bank_embs or None) as float32."""
        qe = np.load(self.dir / "query_embs_pinpoint.npy").astype(np.float32)
        ge = np.load(self.dir / "gallery_embs_pinpoint.npy").astype(np.float32)
        q = self._ids(self._qids, "pinpoint", qe.shape[0], "query")
        g = self._ids(self._gids, "pinpoint", ge.shape[0], "gallery")
        bp = self.dir / "qbank_embs_pinpoint.npy"
        bank = np.load(bp).astype(np.float32) if bp.exists() else None
        return qe, ge, q, g, bank
