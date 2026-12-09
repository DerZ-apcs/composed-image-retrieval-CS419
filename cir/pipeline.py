"""End-to-end Composed Image Retrieval pipeline (zero-shot, raw_sum, combiner, ensemble, reranker)."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml
from PIL import Image

from cir.data import CIRQuery, ImageCatalog
from cir.encoders import GMEQwen2VLEncoder, TextEncoder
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


def build_encoder_from_config(cfg: dict[str, Any]) -> TextEncoder | GMEQwen2VLEncoder:
    """Instantiate a multimodal encoder from config."""
    enc = cfg["encoder"]
    device = resolve_device(str(enc.get("device", "auto")))
    dtype = enc.get("dtype", "auto")
    if dtype == "auto":
        dtype = None
    if enc["loader"] == "gme_qwen2vl":
        return GMEQwen2VLEncoder(
            hf_id=enc["hf_id"],
            dim=int(enc.get("dim", 1536)),
            device=device,
            dtype=dtype,
            min_image_tokens=int(enc.get("min_image_tokens", 128)),
            max_image_tokens=int(enc.get("max_image_tokens", 512)),
            max_length=int(enc.get("context_length", 1024)),
            lora_path=enc.get("lora_checkpoint"),
        )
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
    index: NumpyIndex | None = None,
    *,
    load_models: bool = True,
) -> "CIRPipeline | EnsembleCIRPipeline":
    """Construct CIRPipeline or EnsembleCIRPipeline from config."""
    if "ensemble" in cfg and cfg["ensemble"]:
        low_vram = bool(cfg.get("retrieval", {}).get("low_vram", True))
        members: list[tuple[CIRPipeline, float]] = []
        for member_entry in cfg["ensemble"]:
            sub_cfg = load_config(member_entry["config"])
            if low_vram:
                # Load onto CPU initially; EnsembleCIRPipeline will stage onto GPU one member at a time
                sub_cfg = dict(sub_cfg)
                sub_cfg["encoder"] = dict(sub_cfg["encoder"], device="cpu")
            weight = float(member_entry.get("weight", 1.0))
            idx_dir = member_entry.get("index_dir") or sub_cfg["data"]["index_dir"]
            hub_w = float(
                member_entry.get(
                    "hubness_weight",
                    sub_cfg.get("retrieval", {}).get("hubness_weight", 0.0),
                )
            )
            sub_idx = NumpyIndex.load(idx_dir, hubness_weight=hub_w)
            sub_pipe = build_pipeline_from_config(sub_cfg, sub_idx, load_models=load_models)
            assert isinstance(sub_pipe, CIRPipeline)
            members.append((sub_pipe, weight))

        rerank_cfg = cfg.get("rerank", {})
        reranker: ImageTextReranker | None = None
        if bool(rerank_cfg.get("enabled", False)):
            reranker = create_reranker(cfg)
            if load_models and not low_vram:
                reranker.load()
        ret_cfg = cfg.get("retrieval", {})
        exec_device = resolve_device(str(ret_cfg.get("device", "auto")))
        return EnsembleCIRPipeline(
            members=members,
            reranker=reranker,
            rerank_candidate_k=int(ret_cfg.get("rerank_candidate_k", 50)),
            rerank_weight=float(ret_cfg.get("rerank_weight", 0.5)),
            exec_device=exec_device,
            low_vram=low_vram,
        )

    ret_cfg = cfg.get("retrieval", {})
    hub_w = float(ret_cfg.get("hubness_weight", 0.0))
    if index is None:
        index = NumpyIndex.load(cfg["data"]["index_dir"], hubness_weight=hub_w)
    elif hub_w != 0.0 and index.hubness_weight == 0.0:
        index.hubness_weight = hub_w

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
    reranker = None
    if bool(rerank_cfg.get("enabled", False)):
        reranker = create_reranker(cfg)
        if load_models:
            reranker.load()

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
    """Composable CIR pipeline supporting explicit fusion, raw_sum (MegaPairs), Combiner, and Reranker."""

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

    def get_models_dict(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder,
            "combiner": self.combiner,
            "reranker": self.reranker,
        }

    def _get_reference_embeddings(
        self,
        reference_ids: list[str],
        catalog: ImageCatalog | None = None,
        *,
        raw: bool = False,
    ) -> np.ndarray:
        vecs: list[np.ndarray] = []
        for ref_id in reference_ids:
            row = self.index.id_to_row.get(ref_id)
            if row is not None:
                vecs.append(self.index.get_raw_vector(row) if raw else self.index.mat[row])
                continue
            if catalog is None:
                raise KeyError(
                    f"Reference image {ref_id!r} not in index and no catalog provided"
                )
            with Image.open(catalog.get_path(ref_id)) as img:
                enc = self.encoder.encode_images([img.convert("RGB")])
            v = enc.vecs[0]
            if raw and hasattr(enc, "raw_norms"):
                v = v * float(enc.raw_norms[0])
            vecs.append(v)
        return np.stack(vecs, axis=0)

    def compose_query(
        self,
        query: CIRQuery,
        catalog: ImageCatalog | None = None,
    ) -> np.ndarray:
        """Compute L2-normalised [D] composed query vector."""
        if hasattr(self.encoder, "encode_composed"):
            # Direct MLLM / VLM early-fusion encoder (e.g. GME-Qwen2-VL-2B)
            ref_paths = [catalog.get_path(rid) for rid in query.reference_ids] if catalog else []
            return self.encoder.encode_composed(ref_paths, query.modification_text)

        if self.fusion_method == "raw_sum":
            # Native MegaPairs / BGE-VL multimodal composition: L2_norm(raw_img + raw_txt)
            raw_refs = self._get_reference_embeddings(query.reference_ids, catalog=catalog, raw=True)
            raw_img = raw_refs.mean(axis=0)
            raw_txt = self.encoder.encode_raw(query.modification_text)[0]
            # alpha=0.5 corresponds to equal 1:1 sum; generalises smoothly for tuning
            w_img = 2.0 * self.alpha
            w_txt = 2.0 * (1.0 - self.alpha)
            fused = w_img * raw_img + w_txt * raw_txt
            norm = float(np.linalg.norm(fused))
            return (fused / max(norm, 1e-12)).astype(np.float32)

        ref_vecs = self._get_reference_embeddings(query.reference_ids, catalog=catalog, raw=False)
        text_vec = self.encoder.encode_one(query.modification_text).vecs[0]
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
                metadata={
                    "image_id": img_id,
                    "reference_paths": [catalog.get_path(r) for r in query.reference_ids if r in catalog.id_to_path],
                },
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
        composed = self.compose_query(query, catalog=catalog)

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


class EnsembleCIRPipeline:
    """Weighted score-level ensemble across multiple CIRPipelines (enforcing total <= 4B)."""

    def __init__(
        self,
        members: list[tuple[CIRPipeline, float]],
        reranker: ImageTextReranker | None = None,
        rerank_candidate_k: int = 30,
        rerank_weight: float = 0.5,
        exec_device: str = "cpu",
        low_vram: bool = False,
    ):
        if not members:
            raise ValueError("EnsembleCIRPipeline requires at least one member")
        base_ids = members[0][0].index.image_ids
        for pipe, _ in members[1:]:
            if pipe.index.image_ids != base_ids:
                raise ValueError("All ensemble member indexes must share identical image_ids order")
        self.members = members
        self.image_ids = base_ids
        self.id_to_row = members[0][0].index.id_to_row
        self.n_rows = len(base_ids)
        self.reranker = reranker
        self.rerank_candidate_k = int(rerank_candidate_k)
        self.rerank_weight = float(rerank_weight)
        self.exec_device = exec_device
        self.low_vram = bool(low_vram)

    @staticmethod
    def _move_pipe(pipe: CIRPipeline, target_device: str) -> None:
        import torch

        if getattr(pipe.encoder, "model", None) is not None:
            dtype = torch.float16 if target_device.startswith("cuda") else torch.float32
            pipe.encoder.model.to(target_device, dtype=dtype)
            pipe.encoder.device = target_device
            pipe.encoder.dtype = "float16" if target_device.startswith("cuda") else "float32"
        if pipe.combiner is not None:
            pipe.combiner.to(target_device)
        pipe.device = target_device
        if not target_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_models_dict(self) -> dict[str, Any]:
        models: dict[str, Any] = {}
        for idx, (pipe, _) in enumerate(self.members):
            for k, v in pipe.get_models_dict().items():
                if v is not None:
                    models[f"m{idx}_{k}"] = v
        if self.reranker is not None:
            models["ensemble_reranker"] = self.reranker
        return models

    def retrieve(
        self,
        query: CIRQuery,
        catalog: ImageCatalog | None = None,
        top_k: int = 50,
    ) -> tuple[list[str], np.ndarray, float]:
        started = perf_counter()
        agg_scores = np.zeros(self.n_rows, dtype=np.float32)

        for pipe, weight in self.members:
            if weight == 0.0:
                continue
            q_vec = pipe.compose_query(query, catalog=catalog)
            s = pipe.index.score_all(q_vec)
            # Z-score normalize per query across gallery so heterogeneous models fuse cleanly
            std = float(s.std())
            if std > 1e-8:
                s = (s - float(s.mean())) / std
            agg_scores += float(weight) * s

        for ref_id in query.reference_ids:
            row = self.id_to_row.get(ref_id)
            if row is not None:
                agg_scores[row] = -np.inf

        fetch_k = max(top_k, self.rerank_candidate_k) if self.reranker is not None else top_k
        k = max(1, min(int(fetch_k), self.n_rows))
        cand = np.argpartition(-agg_scores, k - 1)[:k]
        order = np.lexsort((cand, -agg_scores[cand]))
        rows = cand[order]
        ids = [self.image_ids[int(r)] for r in rows]
        scores = agg_scores[rows]

        if self.reranker is not None and catalog is not None and ids:
            candidates = [
                RerankCandidate(
                    candidate_idx=idx,
                    image_path=catalog.get_path(img_id),
                    retrieval_score=float(sc),
                    retrieval_rank=idx + 1,
                    metadata={
                        "image_id": img_id,
                        "reference_paths": [
                            catalog.get_path(r)
                            for r in query.reference_ids
                            if r in catalog.id_to_path
                        ],
                    },
                )
                for idx, (img_id, sc) in enumerate(zip(ids, scores))
            ]
            res = self.reranker.rerank(query.modification_text, candidates, top_k=len(candidates))
            # Blend z-normalized Stage-1 score with z-normalized Stage-2 score
            s1 = scores.copy()
            s1_std = float(s1.std())
            if s1_std > 1e-8:
                s1 = (s1 - float(s1.mean())) / s1_std

            s2_aligned = np.zeros(len(candidates), dtype=np.float32)
            for c_idx, sc2 in zip(res.rows.tolist(), res.scores.tolist()):
                s2_aligned[int(c_idx)] = float(sc2)
            s2_std = float(s2_aligned.std())
            if s2_std > 1e-8:
                s2_aligned = (s2_aligned - float(s2_aligned.mean())) / s2_std

            blended = (1.0 - self.rerank_weight) * s1 + self.rerank_weight * s2_aligned
            new_order = np.argsort(-blended)
            ids = [ids[int(i)] for i in new_order]
            scores = blended[new_order]

        latency_ms = (perf_counter() - started) * 1000.0
        return ids[:top_k], scores[:top_k], latency_ms

    def retrieve_batch(
        self,
        queries: list[CIRQuery],
        catalog: ImageCatalog | None = None,
        top_k: int = 50,
    ) -> tuple[dict[str, list[str]], float]:
        if not queries:
            return {}, 0.0
        if not (self.low_vram and self.exec_device.startswith("cuda")):
            predictions: dict[str, list[str]] = {}
            total_ms = 0.0
            for q in queries:
                ids, _, ms = self.retrieve(q, catalog=catalog, top_k=top_k)
                predictions[q.query_id] = ids
                total_ms += ms
            return predictions, total_ms / len(queries)

        # Low-VRAM staged GPU execution: peak VRAM = max(single model) instead of sum(all models)
        started = perf_counter()
        n_q = len(queries)
        agg_all = np.zeros((n_q, self.n_rows), dtype=np.float32)

        for pipe, weight in self.members:
            if weight == 0.0:
                continue
            self._move_pipe(pipe, self.exec_device)
            try:
                for qi, q in enumerate(queries):
                    q_vec = pipe.compose_query(q, catalog=catalog)
                    s = pipe.index.score_all(q_vec)
                    std = float(s.std())
                    if std > 1e-8:
                        s = (s - float(s.mean())) / std
                    agg_all[qi] += float(weight) * s
            finally:
                self._move_pipe(pipe, "cpu")

        predictions = {}
        fetch_k = max(top_k, self.rerank_candidate_k) if self.reranker is not None else top_k
        k = max(1, min(int(fetch_k), self.n_rows))

        if self.reranker is not None and catalog is not None and not self.reranker.loaded:
            self.reranker.load()

        for qi, q in enumerate(queries):
            agg_scores = agg_all[qi]
            for ref_id in q.reference_ids:
                row = self.id_to_row.get(ref_id)
                if row is not None:
                    agg_scores[row] = -np.inf
            cand = np.argpartition(-agg_scores, k - 1)[:k]
            order = np.lexsort((cand, -agg_scores[cand]))
            rows = cand[order]
            ids = [self.image_ids[int(r)] for r in rows]
            scores = agg_scores[rows]

            if self.reranker is not None and catalog is not None and ids:
                candidates = [
                    RerankCandidate(
                        candidate_idx=idx,
                        image_path=catalog.get_path(img_id),
                        retrieval_score=float(sc),
                        retrieval_rank=idx + 1,
                        metadata={
                            "image_id": img_id,
                            "reference_paths": [
                                catalog.get_path(r)
                                for r in q.reference_ids
                                if r in catalog.id_to_path
                            ],
                        },
                    )
                    for idx, (img_id, sc) in enumerate(zip(ids, scores))
                ]
                res = self.reranker.rerank(q.modification_text, candidates, top_k=len(candidates))
                s1 = scores.copy()
                s1_std = float(s1.std())
                if s1_std > 1e-8:
                    s1 = (s1 - float(s1.mean())) / s1_std
                s2_aligned = np.zeros(len(candidates), dtype=np.float32)
                for c_idx, sc2 in zip(res.rows.tolist(), res.scores.tolist()):
                    s2_aligned[int(c_idx)] = float(sc2)
                s2_std = float(s2_aligned.std())
                if s2_std > 1e-8:
                    s2_aligned = (s2_aligned - float(s2_aligned.mean())) / s2_std
                blended = (1.0 - self.rerank_weight) * s1 + self.rerank_weight * s2_aligned
                new_order = np.argsort(-blended)
                ids = [ids[int(i)] for i in new_order]

            predictions[q.query_id] = ids[:top_k]

        total_ms = (perf_counter() - started) * 1000.0
        return predictions, total_ms / n_q
