"""Unit tests for Bước 2: data loaders, explicit fusion, metrics, submission, pipeline."""

import json
from pathlib import Path

import numpy as np
import pytest

from cir.data import (
    CIRQuery,
    load_cirr_corpus,
    load_cirr_queries,
    load_pinpoint_corpus,
    load_pinpoint_queries,
)
from cir.encoders import Encoded
from cir.eval import evaluate_predictions, export_submission
from cir.fusion import compose_query_embedding, pool_reference_embeddings, slerp, weighted_sum
from cir.index import NumpyIndex
from cir.pipeline import CIRPipeline


class _FakeEncoder:
    """Deterministic stub encoder for offline pipeline unit tests."""

    def __init__(self, text_vecs: dict[str, np.ndarray]):
        self.text_vecs = text_vecs

    def encode_one(self, text: str) -> Encoded:
        vec = self.text_vecs[text].astype(np.float32).reshape(1, -1)
        return Encoded(vecs=vec)


def test_cirr_loaders(tmp_path):
    (tmp_path / "image_splits").mkdir()
    (tmp_path / "captions").mkdir()
    (tmp_path / "image_splits" / "split.rc2.val.json").write_text(
        json.dumps({"dev-1": "./dev/dev-1.png", "dev-2": "./dev/dev-2.png"}),
        encoding="utf-8",
    )
    (tmp_path / "captions" / "cap.rc2.val.json").write_text(
        json.dumps([{"pairid": 101, "reference": "dev-1", "caption": "make it red", "target_hard": "dev-2"}]),
        encoding="utf-8",
    )

    catalog = load_cirr_corpus(tmp_path, split="val")
    assert len(catalog) == 2
    assert catalog.get_path("dev-1") == tmp_path / "dev/dev-1.png"

    queries = load_cirr_queries(tmp_path, split="val")
    assert len(queries) == 1
    assert queries[0].query_id == "101"
    assert queries[0].reference_ids == ["dev-1"]
    assert queries[0].target_ids == ["dev-2"]


def test_pinpoint_multi_image_loader(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    (img_dir / "a.jpg").write_bytes(b"")
    (img_dir / "b.jpg").write_bytes(b"")
    (tmp_path / "queries.jsonl").write_text(
        json.dumps({"query_id": "q1", "reference_ids": ["a", "b"], "modification_text": "combine both"}) + "\n",
        encoding="utf-8",
    )

    catalog = load_pinpoint_corpus(tmp_path)
    assert catalog.image_ids == ["a", "b"]
    queries = load_pinpoint_queries(tmp_path)
    assert queries[0].reference_ids == ["a", "b"]


def test_explicit_fusion_slerp_and_multi_image():
    v0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    mid_slerp = slerp(v0, v1, alpha=0.5)
    mid_lin = weighted_sum(v0, v1, alpha=0.5)
    assert np.allclose(mid_slerp, mid_lin, atol=1e-5)
    assert np.isclose(np.linalg.norm(mid_slerp), 1.0)

    # Collinear fallback should not produce NaNs
    same = slerp(v0, v0, alpha=0.5)
    assert np.allclose(same, v0)

    # Multi-image pooling + compose
    pooled = pool_reference_embeddings(np.stack([v0, v1], axis=0))
    assert np.isclose(np.linalg.norm(pooled), 1.0)
    composed = compose_query_embedding(np.stack([v0, v1]), v1, method="slerp", alpha=0.5)
    assert np.isclose(np.linalg.norm(composed), 1.0)


def test_metrics_and_submission_export(tmp_path):
    preds = {
        "q1": ["a", "b", "c", "a"],
        "q2": ["x", "y", "z"],
    }
    gt = {
        "q1": ["b"],
        "q2": ["x"],
    }
    metrics = evaluate_predictions(preds, gt, ks=(1, 5, 10, 25, 50))
    assert metrics["Recall@1"] == pytest.approx(0.5)
    assert metrics["Recall@5"] == pytest.approx(1.0)
    assert metrics["mAP@5"] == pytest.approx((0.5 + 1.0) / 2.0)

    out_json = export_submission(preds, tmp_path / "sub.json", top_k=2)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["q1"] == ["a", "b"]  # deduplicated & clamped
    assert loaded["q2"] == ["x", "y"]

    with pytest.raises(ValueError):
        export_submission(preds, tmp_path / "bad.json", top_k=51)


def test_cir_pipeline_retrieve_batch():
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],  # ref
            [0.0, 1.0, 0.0],  # target
            [0.0, 0.0, 1.0],  # distractor
        ],
        dtype=np.float32,
    )
    index = NumpyIndex(vecs, ["ref", "target", "other"])
    encoder = _FakeEncoder({"turn into y": np.array([0.0, 1.0, 0.0], dtype=np.float32)})
    pipeline = CIRPipeline(encoder=encoder, index=index, fusion_method="slerp", alpha=0.2)

    q = CIRQuery(query_id="q1", reference_ids=["ref"], modification_text="turn into y")
    preds, avg_ms = pipeline.retrieve_batch([q], top_k=2)
    assert preds["q1"][0] == "target"
    assert "ref" not in preds["q1"]
    assert avg_ms >= 0.0
