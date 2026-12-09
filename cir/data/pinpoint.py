"""PinPoint loaders (inference only: never train or fine-tune on PinPoint).

The gallery is every image in ``<root>/images`` (as fetched by
scripts/download_pinpoint_images.py); the image id is the file stem.

Queries are read from ``queries_file`` or, by default, the first of
``queries.jsonl`` / ``queries.json`` / ``queries.csv`` found in ``<root>``.
Field names are matched leniently because the Codabench phase files may name
them differently:

* id:        query_id | input_id | id
* refs:      reference_ids | reference_images | reference_id | reference
* text:      modification_text | text | query | caption | instruction
* targets:   target_ids | targets | target_id   (optional)

List fields may be JSON lists or strings separated by ``|``, ``;`` or ``,``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .types import CIRQuery, ImageCatalog

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_ID_KEYS = ("query_id", "input_id", "id")
_REF_KEYS = ("reference_ids", "reference_images", "reference_id", "reference")
_TEXT_KEYS = ("modification_text", "text", "query", "caption", "instruction")
_TARGET_KEYS = ("target_ids", "targets", "target_id")
_DEFAULT_QUERY_FILES = ("queries.jsonl", "queries.json", "queries.csv")


def load_pinpoint_corpus(root: str | Path, images_dir: str = "images") -> ImageCatalog:
    img_dir = Path(root) / images_dir
    if not img_dir.is_dir():
        raise FileNotFoundError(f"{img_dir} not found: run scripts/download_pinpoint_images.py")
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
    return ImageCatalog({p.stem: p for p in files})


def _pick(row: dict[str, Any], keys: Iterable[str]) -> Any:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return None


def _as_id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    s = str(value).strip()
    if s.startswith("["):
        try:
            return _as_id_list(json.loads(s))
        except json.JSONDecodeError:
            pass
    for sep in ("|", ";", ","):
        if sep in s:
            return [p.strip() for p in s.split(sep) if p.strip()]
    return [s] if s else []


def _read_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if path.suffix == ".json":
        data = json.loads(text)
        return data if isinstance(data, list) else list(data.values())
    if path.suffix == ".csv":
        return list(csv.DictReader(text.splitlines()))
    raise ValueError(f"Unsupported queries file type: {path}")


def load_pinpoint_queries(
    root: str | Path, queries_file: str | Path | None = None
) -> list[CIRQuery]:
    root = Path(root)
    if queries_file is not None:
        path = Path(queries_file)
    else:
        found = [root / n for n in _DEFAULT_QUERY_FILES if (root / n).exists()]
        if not found:
            raise FileNotFoundError(
                f"No queries file in {root} (looked for {_DEFAULT_QUERY_FILES}); pass queries_file"
            )
        path = found[0]

    queries: list[CIRQuery] = []
    for i, row in enumerate(_read_rows(path)):
        qid = _pick(row, _ID_KEYS)
        refs = _as_id_list(_pick(row, _REF_KEYS))
        text = _pick(row, _TEXT_KEYS)
        if qid is None or not refs or text is None:
            raise ValueError(f"{path} row {i}: missing id, reference images or text: {row}")
        # Reference ids may be given as file names; the catalog uses stems.
        refs = [Path(r).stem if Path(r).suffix.lower() in _IMAGE_EXTS else r for r in refs]
        queries.append(
            CIRQuery(
                query_id=str(qid),
                reference_ids=refs,
                modification_text=str(text).strip(),
                target_ids=_as_id_list(_pick(row, _TARGET_KEYS)),
            )
        )
    return queries
