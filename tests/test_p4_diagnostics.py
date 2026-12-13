"""Tests for notebook 08 helper scripts (members check, QB-Norm diagnosis, system report)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cir.data import load_cirr_layout
from cir.eval.outputs import save_cirr_split
from tests.test_p4 import _make_cirr, _run


def _write_member(out: Path, cirr: Path, quality: float, rng, shuffle_ids: bool, claim: bool = True) -> None:
    lay = load_cirr_layout(cirr, "val")
    nq, ng = len(lay["query_ids"]), len(lay["gallery_ids"])
    sims = rng.normal(0, 0.1, size=(nq, ng)).astype(np.float32)
    for r, t in enumerate(lay["target_cols"]):
        if t >= 0:
            sims[r, t] += quality
    for r, cols in enumerate(lay["ref_cols"]):
        sims[r, cols] += 1.0
    from cir.fusion.score_fusion import cirr_metrics, mask_columns
    met = cirr_metrics(mask_columns(sims, lay["ref_cols"]), lay["target_cols"], lay["subset_cols"])
    bank = rng.normal(0, 0.1, size=(30, ng)).astype(np.float32)
    q_ids, g_ids = list(lay["query_ids"]), list(lay["gallery_ids"])
    if shuffle_ids:   # file id sai thứ tự so với ma trận: id không phản ánh đúng hàng/cột
        rng.shuffle(g_ids)
    save_cirr_split(out, "cirr_dev", sims, q_ids, g_ids, bank)
    if claim:
        (out / "metrics_dev.json").write_text(json.dumps({"cirr_dev": {k: 100 * v for k, v in met.items()}}))


def test_check_members_detects_wrong_ids(tmp_path):
    rng = np.random.default_rng(1)
    cirr = tmp_path / "cirr"
    _make_cirr(cirr, "val", 60, 40, rng)
    _write_member(tmp_path / "good", cirr, 0.6, rng, shuffle_ids=False)
    _write_member(tmp_path / "bad", cirr, 0.6, rng, shuffle_ids=True)
    out = tmp_path / "rep"
    _run("scripts/p4_check_members.py", "--cirr-root", str(cirr), "--members", f"good={tmp_path / 'good'}",
         f"bad={tmp_path / 'bad'}", "--out-dir", str(out))
    rep = json.loads((out / "members_check.json").read_text())["cirr_dev"]
    assert rep["good"]["verdict"] == "ok"
    assert rep["bad"]["verdict"] == "ids_wrong_canonical_matches"


def test_qbnorm_diagnosis_runs(tmp_path):
    rng = np.random.default_rng(2)
    cirr = tmp_path / "cirr"
    _make_cirr(cirr, "val", 60, 40, rng)
    _write_member(tmp_path / "m", cirr, 0.6, rng, shuffle_ids=False)
    out = tmp_path / "rep"
    _run("scripts/p4_qbnorm_diagnosis.py", "--cirr-root", str(cirr), "--members", f"m={tmp_path / 'm'}", "--out-dir", str(out))
    rep = json.loads((out / "qbnorm_diagnosis.json").read_text())
    assert "z_scale" in rep["m"] and "raw_cosine_scale" in rep["m"] and "_summary" in rep


def test_system_report(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    (a / "profile.json").write_text(json.dumps({"avg_latency_ms": 100, "peak_vram_mb": 3000, "params_total_p4": 1_300_000_000,
                                               "precision": "bfloat16"}))
    (b / "profile.json").write_text(json.dumps({"avg_latency_ms": 200, "peak_vram_mb": 6000,
                                               "parameter_counts": {"gme": 2_210_000_000, "total": 2_210_000_000}}))
    out = tmp_path / "rep"
    _run("scripts/p4_system_report.py", "--component", f"a={a}", "--component", f"b={b}", "--out-dir", str(out))
    s = json.loads((out / "system_report.json").read_text())["summary"]
    assert s["params_complete"] and s["within_4B"] and abs(s["total_params"] - 3.51e9) < 1e6
    assert s["peak_vram_mb_sequential_max"] == 6000 and s["peak_vram_mb_if_all_resident"] == 9000
