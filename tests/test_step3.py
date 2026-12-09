"""Unit tests for Bước 3: Combiner, SystemProfiler, and Reranker integration."""

import json

import numpy as np
import pytest
import torch

from cir.data import CIRQuery, ImageCatalog
from cir.encoders import Encoded
from cir.eval import SystemProfiler, check_parameter_budget, count_parameters
from cir.fusion import Combiner
from cir.index import NumpyIndex
from cir.pipeline import CIRPipeline
from cir.rerank import RerankCandidate, RerankResult


class _FakeEncoder:
    def __init__(self, text_vecs: dict[str, np.ndarray]):
        self.text_vecs = text_vecs

    def encode_one(self, text: str) -> Encoded:
        return Encoded(vecs=self.text_vecs[text].astype(np.float32).reshape(1, -1))


class _FakeReranker:
    loaded = True

    def load(self):
        return self

    def status(self):
        return {"loaded": True}

    def rerank(self, query: str, candidates: list[RerankCandidate], top_k: int) -> RerankResult:
        # Reverse order so candidate_idx=1 gets ranked highest by Stage-2
        reversed_cands = list(reversed(candidates))[:top_k]
        rows = np.array([c.candidate_idx for c in reversed_cands], dtype=np.int64)
        scores = np.linspace(0.9, 0.1, num=len(rows), dtype=np.float32)
        return RerankResult(
            rows=rows,
            scores=scores,
            details={},
            selected_metadata={},
            score_kind="fake",
            mode="itm",
            backend="fake",
            model_name="fake",
            latency_ms=0.1,
            effective_batch_size=1,
        )


def test_combiner_forward_loss_and_checkpoint(tmp_path):
    model = Combiner(embed_dim=16, hidden_dim=32, dropout=0.0)
    img = torch.randn(4, 16)
    txt = torch.randn(4, 16)
    tgt = torch.randn(4, 16)

    out = model(img, txt)
    assert out.shape == (4, 16)
    assert torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-5)

    loss = model.contrastive_loss(img, txt, tgt)
    assert loss.ndim == 0
    loss.backward()

    ckpt = model.save(tmp_path / "combiner.pt")
    reloaded = Combiner.load(ckpt, device="cpu")
    vec = reloaded.combine_numpy(img[0].numpy(), txt[0].numpy(), device="cpu")
    assert vec.shape == (16,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_system_profiler_and_budget(tmp_path):
    model = Combiner(embed_dim=16, hidden_dim=32, dropout=0.0)
    n_params = count_parameters(model)
    assert n_params > 0

    breakdown = check_parameter_budget({"combiner": model}, max_params=10_000_000, enforce=True)
    assert breakdown["total"] == n_params

    with pytest.raises(ValueError, match="exceed CS419 limit"):
        check_parameter_budget({"combiner": model}, max_params=10, enforce=True)

    with SystemProfiler(models={"combiner": model}) as prof:
        _ = model(torch.randn(2, 16), torch.randn(2, 16))

    report = prof.build_report(num_queries=2, enforce_budget=True)
    out = report.save(tmp_path / "profile.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["num_queries"] == 2
    assert data["parameter_counts"]["total"] == n_params
    assert data["peak_ram_mb"] > 0


def test_pipeline_with_combiner_and_reranker(tmp_path):
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    index = NumpyIndex(vecs, ["ref", "cand1", "cand2"])
    catalog = ImageCatalog({k: tmp_path / f"{k}.jpg" for k in ["ref", "cand1", "cand2"]})
    encoder = _FakeEncoder({"change": np.array([0.0, 1.0, 0.0], dtype=np.float32)})
    combiner = Combiner(embed_dim=3, hidden_dim=8, dropout=0.0)

    pipeline = CIRPipeline(
        encoder=encoder,
        index=index,
        fusion_method="combiner",
        combiner=combiner,
        reranker=_FakeReranker(),
        rerank_candidate_k=2,
    )
    q = CIRQuery(query_id="q1", reference_ids=["ref"], modification_text="change")
    ids, scores, ms = pipeline.retrieve(q, catalog=catalog, top_k=2)
    assert len(ids) == 2
    assert "ref" not in ids
    assert ms >= 0.0
