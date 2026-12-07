"""End-to-end Composed Image Retrieval pipeline (zero-shot & extensible)."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml
from PIL import Image

from cir.data import CIRQuery, ImageCatalog
from cir.encoders import TextEncoder
from cir.fusion import compose_query_embedding
from cir.index import NumpyIndex


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def build_encoder_from_config(cfg: dict[str, Any]) -> TextEncoder:
    """Instantiate a multimodal encoder from config."""
    enc = cfg["encoder"]
    device = _resolve_device(str(enc.get("device", "auto")))
    dtype = enc.get("dtype", "auto")
    if dtype == "auto":
        dtype = None
    return TextEncoder(
        hf_id=enc["hf_id"],
        loader=enc["loader"],
        dim=int(enc["dim"]),
        context_length=int(enc.get("context_length", 64)),
        device=device,
        dtype=dtype,
        revision=enc.get("hf_revision"),
        normalized=bool(enc.get("normalized", True)),
        walk_type=enc.get("walk_type"),
    )


class CIRPipeline:
    """Zero-shot / explicit-fusion CIR pipeline."""

    def __init__(
        self,
        encoder: TextEncoder,
        index: NumpyIndex,
        fusion_method: str = "slerp",
        alpha: float = 0.5,
    ):
        self.encoder = encoder
        self.index = index
        self.fusion_method = fusion_method
        self.alpha = float(alpha)

    def _get_reference_embeddings(
        self,
        reference_ids: list[str],
        catalog: ImageCatalog | None = None,
    ) -> np.ndarray:
        vecs: list[np.ndarray] = []
        for ref_id in reference_ids:
            row = self.index.id_to_row.get(ref_id)
            if row is not None:
                vecs.append(self.index.mat[row])
                continue
            if catalog is None:
                raise KeyError(
                    f"Reference image {ref_id!r} not in index and no catalog provided"
                )
            with Image.open(catalog.get_path(ref_id)) as img:
                enc = self.encoder.encode_image(img.convert("RGB"))
            vecs.append(enc.vecs[0])
        return np.stack(vecs, axis=0)

    def retrieve(
        self,
        query: CIRQuery,
        catalog: ImageCatalog | None = None,
        top_k: int = 50,
    ) -> tuple[list[str], np.ndarray, float]:
        """Run CIR for a single query and return (ranked_ids, scores, latency_ms)."""
        started = perf_counter()
        ref_vecs = self._get_reference_embeddings(query.reference_ids, catalog=catalog)
        text_vec = self.encoder.encode_one(query.modification_text).vecs[0]
        composed = compose_query_embedding(
            ref_vecs,
            text_vec,
            method=self.fusion_method,
            alpha=self.alpha,
        )
        ids, scores = self.index.search_ids(
            composed,
            k=top_k,
            exclude_ids=query.reference_ids,
        )
        latency_ms = (perf_counter() - started) * 1000.0
        return ids, scores, latency_ms

    def retrieve_batch(
        self,
        queries: list[CIRQuery],
        catalog: ImageCatalog | None = None,
        top_k: int = 50,
    ) -> tuple[dict[str, list[str]], float]:
        """Run CIR over all queries and return (predictions, avg_latency_ms)."""
        predictions: dict[str, list[str]] = {}
        total_ms = 0.0
        for q in queries:
            ids, _, ms = self.retrieve(q, catalog=catalog, top_k=top_k)
            predictions[q.query_id] = ids
            total_ms += ms
        avg_ms = total_ms / len(queries) if queries else 0.0
        return predictions, avg_ms
