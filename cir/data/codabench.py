"""Codabench competition phase loader (images.csv, queries.csv, optional gt.csv)."""

from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path

from .catalog import CIRQuery, ImageCatalog


def load_codabench_phase(
    phase_dir: str | Path,
    images_root: str | Path = "data/cirr",
) -> tuple[ImageCatalog, list[CIRQuery]]:
    """Load gallery catalog and ordered queries from a Codabench phase folder.

    Expected files in ``phase_dir``:
      - ``images.csv`` with columns ``image_id,location``
      - ``queries.csv`` with columns ``input_id,instruction,reference_image_id,reference_image_id_2``
      - optional ``gt.csv`` with columns ``query_index,retrieved_image_id``
    """
    p_dir = Path(phase_dir)
    img_root = Path(images_root)

    images_csv = p_dir / "images.csv"
    queries_csv = p_dir / "queries.csv"
    gt_csv = p_dir / "gt.csv"

    if not images_csv.exists():
        raise FileNotFoundError(f"Missing images.csv in {p_dir}")
    if not queries_csv.exists():
        raise FileNotFoundError(f"Missing queries.csv in {p_dir}")

    id_to_path: dict[str, Path] = {}
    with images_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row["image_id"].strip()
            loc = row["location"].strip().lstrip("./")
            id_to_path[img_id] = img_root / loc

    gt_map: dict[str, list[str]] = defaultdict(list)
    if gt_csv.exists():
        with gt_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                qid = row["query_index"].strip()
                tid = row["retrieved_image_id"].strip()
                if tid:
                    gt_map[qid].append(tid)

    queries: list[CIRQuery] = []
    with queries_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = row["input_id"].strip()
            instruction = row["instruction"].strip()
            refs: list[str] = []
            r1 = (row.get("reference_image_id") or "").strip()
            r2 = (row.get("reference_image_id_2") or "").strip()
            if r1 and r1.lower() not in ("none", "null", "nan"):
                refs.append(r1)
            if r2 and r2.lower() not in ("none", "null", "nan"):
                refs.append(r2)
            queries.append(
                CIRQuery(
                    query_id=qid,
                    reference_ids=refs,
                    modification_text=instruction,
                    target_ids=list(gt_map.get(qid, ())),
                )
            )

    return ImageCatalog(id_to_path), queries
