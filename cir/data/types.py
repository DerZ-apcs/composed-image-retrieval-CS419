"""Core data types shared by loaders, pipeline and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping


@dataclass
class CIRQuery:
    """One composed query: reference image(s) + modification text.

    ``target_ids`` is empty for test splits (no ground truth).
    ``subset_ids`` holds the CIRR ``img_set`` members (used for Recall_subset);
    empty when the dataset has no such notion.
    """

    query_id: str
    reference_ids: list[str]
    modification_text: str
    target_ids: list[str] = field(default_factory=list)
    subset_ids: list[str] = field(default_factory=list)


class ImageCatalog:
    """Ordered mapping image_id -> image file path."""

    def __init__(self, paths: Mapping[str, str | Path]):
        self._paths: dict[str, Path] = {str(k): Path(v) for k, v in paths.items()}
        self.image_ids: list[str] = list(self._paths.keys())

    def __len__(self) -> int:
        return len(self._paths)

    def __contains__(self, image_id: object) -> bool:
        return image_id in self._paths

    def __iter__(self) -> Iterator[str]:
        return iter(self.image_ids)

    def get_path(self, image_id: str) -> Path:
        try:
            return self._paths[image_id]
        except KeyError:
            raise KeyError(f"Image id {image_id!r} not in catalog") from None

    def missing_files(self) -> list[str]:
        """Image ids whose file does not exist on disk (sanity check)."""
        return [i for i, p in self._paths.items() if not p.exists()]
