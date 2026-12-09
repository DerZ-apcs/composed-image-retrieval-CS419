"""Unit tests for Phase 1 & Phase 2 upgrades: img_set hard negatives, CSLS/QB-Norm, raw_sum, Ensemble, Qwen2VL."""

import json

import numpy as np
import torch

from cir.data import CIRQuery, load_cirr_queries
from cir.encoders import Encoded, GMEQwen2VLEncoder, SUPPORTED_LOADERS
from cir.fusion import Combiner
from cir.index import NumpyIndex, apply_csls_scores, apply_inverted_softmax, compute_csls_hubness
from cir.pipeline import CIRPipeline, EnsembleCIRPipeline
from cir.rerank import create_reranker


class _RawStubEncoder:
    def __init__(self, raw_txts: dict[str, np.ndarray]):
        self.raw_txts = raw_txts

    def encode_raw(self, text: str) -> np.ndarray:
        return self.raw_txts[text].astype(np.float32).reshape(1, -1)

    def encode_one(self, text: str) -> Encoded:
        v = self.raw_txts[text].astype(np.float32)
        v = v / np.linalg.norm(v)
        return Encoded(vecs=v.reshape(1, -1))


def test_cirr_img_set_group_ids_parsed(tmp_path):
    (tmp_path / "captions").mkdir()
    (tmp_path / "captions" / "cap.rc2.train.json").write_text(
        json.dumps(
            [
                {
                    "pairid": 1,
                    "reference": "img_ref",
                    "target_hard": "img_tgt",
                    "caption": "add snow",
                    "img_set": {"members": ["img_ref", "img_tgt", "hn_1", "hn_2"]},
                }
            ]
        ),
        encoding="utf-8",
    )
    qs = load_cirr_queries(tmp_path, split="train")
    assert qs[0].group_ids == ["img_ref", "img_tgt", "hn_1", "hn_2"]


def test_combiner_hard_negative_loss():
    comb = Combiner(embed_dim=8, hidden_dim=16, dropout=0.0)
    img = torch.randn(4, 8)
    txt = torch.randn(4, 8)
    tgt = torch.randn(4, 8)
    hn = torch.randn(4, 3, 8)
    mask = torch.tensor(
        [[True, True, False], [True, False, False], [False, False, False], [True, True, True]]
    )
    loss = comb.contrastive_loss(
        img, txt, tgt, hard_neg_feats=hn, hard_neg_mask=mask, hard_neg_margin=0.05
    )
    assert torch.isfinite(loss)
    loss.backward()


def test_csls_qbnorm_and_index_persistence(tmp_path):
    rng = np.random.default_rng(7)
    qb = rng.normal(size=(20, 8)).astype(np.float32)
    qb /= np.linalg.norm(qb, axis=1, keepdims=True)
    gal = rng.normal(size=(6, 8)).astype(np.float32)
    norms = np.linalg.norm(gal, axis=1).astype(np.float32)
    gal_n = gal / norms[:, None]

    csls_prior = compute_csls_hubness(qb, gal_n, knn=5)
    qbn_prior = apply_inverted_softmax(qb, gal_n, temperature=15.0)
    assert csls_prior.shape == (6,)
    assert qbn_prior.shape == (6,)
    adj = apply_csls_scores(np.ones(6, dtype=np.float32), csls_prior, beta=0.5)
    assert adj.shape == (6,)

    idx = NumpyIndex(gal_n, [f"id_{i}" for i in range(6)], raw_norms=norms, hubness_prior=qbn_prior, hubness_weight=0.3)
    idx.save(tmp_path / "idx")
    loaded = NumpyIndex.load(tmp_path / "idx", hubness_weight=0.3)
    assert np.allclose(loaded.get_raw_vector(0), gal[0], atol=1e-5)
    ids, _ = loaded.search_ids(gal_n[1], k=3, exclude_ids=["id_1"])
    assert "id_1" not in ids


def test_raw_sum_and_ensemble_pipeline():
    vecs_a = np.array([[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]], dtype=np.float32)
    norms_a = np.array([2.0, 2.0, 2.0], dtype=np.float32)
    idx_a = NumpyIndex(vecs_a, ["ref", "tgt", "other"], raw_norms=norms_a)
    enc_a = _RawStubEncoder({"shift": np.array([-2.0, 4.0], dtype=np.float32)})
    pipe_a = CIRPipeline(encoder=enc_a, index=idx_a, fusion_method="raw_sum", alpha=0.5)

    idx_b = NumpyIndex(vecs_a, ["ref", "tgt", "other"])
    enc_b = _RawStubEncoder({"shift": np.array([0.0, 1.0], dtype=np.float32)})
    pipe_b = CIRPipeline(encoder=enc_b, index=idx_b, fusion_method="slerp", alpha=0.2)

    ens = EnsembleCIRPipeline([(pipe_a, 1.0), (pipe_b, 0.5)])
    q = CIRQuery(query_id="q1", reference_ids=["ref"], modification_text="shift")
    ids, scores, _ = ens.retrieve(q, top_k=2)
    assert ids[0] == "tgt"
    assert "ref" not in ids
    assert len(scores) == 2


def test_phase2_exports_and_factory():
    assert "bge_vl" in SUPPORTED_LOADERS
    enc = GMEQwen2VLEncoder(device="cpu")
    assert enc.dim == 1536
    reranker = create_reranker({"rerank": {"backend": "qwen2vl", "device": "cpu"}})
    assert not reranker.loaded
