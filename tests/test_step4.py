"""Tests for CS419 submission CSV/ZIP export, overall score and duplicate handling."""

import csv
import json
import zipfile

import pytest

from cir.eval import (
    average_precision_at_k,
    evaluate_predictions,
    export_submission,
    overall_score,
)


def test_submission_zip_layout_and_rows(tmp_path):
    preds = {"q2": ["x", "y", "x"], "q1": ["a"]}
    out = export_submission(preds, tmp_path / "sub.zip", top_k=50, query_order=["q1", "q2", "q3"])
    with zipfile.ZipFile(out) as zf:
        assert zf.namelist() == ["submission.csv"]
        rows = list(csv.reader(zf.read("submission.csv").decode("utf-8").splitlines()))
    assert rows[0] == ["input_id", "image_ids"]
    assert rows[1] == ["q1", json.dumps(["a"])]
    assert rows[2] == ["q2", json.dumps(["x", "y"])]  # deduplicated
    assert rows[3] == ["q3", "[]"]  # missing query -> empty ranking


def test_duplicate_relevant_counts_once():
    assert average_precision_at_k(["a", "a"], {"a", "b"}, k=2) == pytest.approx(0.5)


def test_overall_score_harmonic_mean():
    perfect = evaluate_predictions({"q": ["t"]}, {"q": ["t"]})
    s = overall_score(perfect)
    assert s["weighted_mAP"] == pytest.approx(1.0)
    assert s["overall"] == pytest.approx(1.0)

    zero = evaluate_predictions({"q": ["x"]}, {"q": ["t"]})
    assert overall_score(zero)["overall"] == 0.0
