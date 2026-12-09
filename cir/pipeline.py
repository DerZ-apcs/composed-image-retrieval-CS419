"""End-to-end Composed Image Retrieval pipeline (zero-shot, combiner, reranker)."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml
from PIL import Image

from cir.data import CIRQuery, ImageCatalog
from cir.encoders import TextEncoder
from cir.fusion import (
    Combiner,
    compose_query_embedding,
    pool_reference_embeddings,
    weighted_rrf,
)
from cir.index import NumpyIndex
from cir.rerank import ImageTextReranker, RerankCandidate, create_reranker


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def build_encoder_from_config(cfg: dict[str, Any]) -> TextEncoder:
    """Instantiate a multimodal encoder from config."""
    enc = cfg["encoder"]
    device = resolve_device(str(enc.get("device", "auto")))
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


def build_pipeline_from_config(
    cfg: dict[str, Any],
    index: NumpyIndex,
    *,
    load_models: bool = True,
) -> "CIRPipeline":
    """Construct CIRPipeline (encoder, optional combiner, optional reranker) from config."""
    encoder = build_encoder_from_config(cfg)
    if load_models:
        encoder.load()

    fusion_cfg = cfg.get("fusion", {})
    fusion_method = str(fusion_cfg.get("method", "slerp"))
    alpha = float(fusion_cfg.get("alpha", 0.5))
    device = resolve_device(str(cfg.get("encoder", {}).get("device", "auto")))

    combiner: Combiner | None = None
    ckpt_path = fusion_cfg.get("combiner_checkpoint")
    if fusion_method == "combiner":
        if not ckpt_path:
            raise ValueError("fusion.method='combiner' requires fusion.combiner_checkpoint")
        combiner = Combiner.load(ckpt_path, device=device)

    rerank_cfg = cfg.get("rerank", {})
    reranker: ImageTextReranker | None = None
    if bool(rerank_cfg.get("enabled", False)):
        reranker = create_reranker(cfg)
        if load_models:
            reranker.load()

    ret_cfg = cfg.get("retrieval", {})
    return CIRPipeline(
        encoder=encoder,
        index=index,
        fusion_method=fusion_method,
        alpha=alpha,
        combiner=combiner,
        reranker=reranker,
        rerank_candidate_k=int(ret_cfg.get("rerank_candidate_k", 100)),
        device=device,
    )


class CIRPipeline:
    """Composable CIR pipeline supporting explicit fusion, Combiner, and Reranker."""

    def __init__(
        self,
        encoder: TextEncoder,
        index: NumpyIndex,
        fusion_method: str = "slerp",
        alpha: float = 0.5,
        combiner: Combiner | None = None,
        reranker: ImageTextReranker | None = None,
        rerank_candidate_k: int = 100,
        device: str = "cpu",
    ):
        self.encoder = encoder
        self.index = index
        self.fusion_method = fusion_method
        self.alpha = float(alpha)
        self.combiner = combiner
        self.reranker = reranker
        self.rerank_candidate_k = int(rerank_candidate_k)
        self.device = device
        if self.fusion_method == "combiner" and self.combiner is None:
            raise ValueError("combiner must be provided when fusion_method='combiner'")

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

    def _compose(self, ref_vecs: np.ndarray, text_vec: np.ndarray) -> np.ndarray:
        if self.fusion_method == "combiner":
            assert self.combiner is not None
            pooled_ref = pool_reference_embeddings(ref_vecs)
            return self.combiner.combine_numpy(pooled_ref, text_vec, device=self.device)
        return compose_query_embedding(
            ref_vecs,
            text_vec,
            method=self.fusion_method,
            alpha=self.alpha,
        )

    def _apply_rerank(
        self,
        query: CIRQuery,
        stage1_ids: list[str],
        stage1_scores: np.ndarray,
        catalog: ImageCatalog,
        top_k: int,
    ) -> tuple[list[str], np.ndarray]:
        assert self.reranker is not None
        candidates = [
            RerankCandidate(
                candidate_idx=idx,
                image_path=catalog.get_path(img_id),
                retrieval_score=float(score),
                retrieval_rank=idx + 1,
                metadata={"image_id": img_id},
            )
            for idx, (img_id, score) in enumerate(zip(stage1_ids, stage1_scores))
        ]
        res = self.reranker.rerank(
            query.modification_text,
            candidates,
            top_k=len(candidates),
        )
        stage1_order = np.arange(len(candidates), dtype=np.int64)
        stage2_order = np.asarray(res.rows, dtype=np.int64)
        fused_idx, fused_scores = weighted_rrf(
            [(stage1_order, 1.0), (stage2_order, 1.0)],
            k=top_k,
        )
        return [stage1_ids[int(i)] for i in fused_idx], fused_scores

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
        composed = self._compose(ref_vecs, text_vec)

        fetch_k = max(top_k, self.rerank_candidate_k) if self.reranker is not None else top_k
        ids, scores = self.index.search_ids(
            composed,
            k=fetch_k,
            exclude_ids=query.reference_ids,
        )

        if self.reranker is not None and catalog is not None and ids:
            ids, scores = self._apply_rerank(query, ids, scores, catalog, top_k=top_k)

        latency_ms = (perf_counter() - started) * 1000.0
        return ids[:top_k], scores[:top_k], latency_ms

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
