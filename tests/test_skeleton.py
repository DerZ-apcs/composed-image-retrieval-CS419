"""Smoke tests for the ported MARVIS core modules in cir."""

import numpy as np

from cir.encoders import Encoded, SUPPORTED_LOADERS, TextEncoder
from cir.fusion import weighted_rrf
from cir.index import NumpyIndex, VectorIndex
from cir.rerank import RerankCandidate, RerankResult, create_reranker


def test_numpy_index_search_and_persistence(tmp_path):
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(5, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [f"img_{i}" for i in range(5)]

    index = NumpyIndex(vecs, ids)
    assert isinstance(index, VectorIndex)
    saved_dir = index.save(tmp_path / "idx")
    reloaded = NumpyIndex.load(saved_dir)

    hits, scores = reloaded.search_ids(vecs[2], k=3, exclude_ids=["img_2"])
    assert len(hits) == 3
    assert "img_2" not in hits
    assert np.all(scores[:-1] >= scores[1:])


def test_weighted_rrf():
    r1 = np.array([10, 20, 30], dtype=np.int64)
    r2 = np.array([20, 10, 40], dtype=np.int64)
    rows, scores = weighted_rrf([(r1, 1.0), (r2, 1.0)], k=3)
    assert len(rows) == 3
    assert set(rows[:2].tolist()) == {10, 20}
    assert scores[0] >= scores[1] >= scores[2]


def test_reranker_factory_and_encoder_exports():
    assert "openclip" in SUPPORTED_LOADERS
    assert TextEncoder is not None
    assert Encoded is not None
    assert RerankCandidate is not None
    assert RerankResult is not None
    reranker = create_reranker({"rerank": {"backend": "transformers", "device": "cpu"}})
    assert not reranker.loaded
