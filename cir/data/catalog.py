"""Common data structures and image catalog for CIR datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class CIRQuery:
    """Single composed image retrieval query (supports 1 or more reference images)."""

    query_id: str
    reference_ids: list[str]
    modification_text: str
    target_ids: list[str] = field(default_factory=list)
    group_ids: list[str] = field(default_factory=list)


class ImageCatalog:
    """Maps canonical image IDs to local image file paths."""

    def __init__(self, id_to_path: dict[str, Path]):
        self.id_to_path = {str(k): Path(v) for k, v in id_to_path.items()}
        self.image_ids = sorted(self.id_to_path.keys())

    def __len__(self) -> int:
        return len(self.image_ids)

    def get_path(self, image_id: str) -> Path:
        if image_id not in self.id_to_path:
            raise KeyError(f"Unknown image_id: {image_id!r}")
        return self.id_to_path[image_id]

    @classmethod
    def from_directory(
        cls,
        root: str | Path,
        extensions: Iterable[str] = (".jpg", ".jpeg", ".png", ".webp"),
    ) -> "ImageCatalog":
        """Scan a directory recursively and use file stem as image_id."""
        base = Path(root)
        exts = {e.lower() for e in extensions}
        mapping: dict[str, Path] = {}
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix.lower() in exts:
                mapping[path.stem] = path
        return cls(mapping)
