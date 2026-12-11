"""Tests for the P4 pipeline: score fusion, output contract, ensemble search, submission, training, LoRA merge."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from cir.data import load_cirr_layout, load_triplet_dataset
from cir.eval.outputs import MemberOutputs, save_cirr_split
from cir.fusion.score_fusion import (
    align_matrix,
    canonical_id,
    cirr_metrics,
    mask_columns,
    normalize_member,
    qbnorm_prior,
    topk_ids,
    zscore_rows,
)

REPO = Path(__file__).resolve().parents[1]


ENV = {**os.environ, "PYTHONPATH": str(REPO)}


def _proc(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True, env=ENV)


def _run(*args: str) -> str:
    res = _proc(*args)
    assert res.returncode == 0, res.stdout + res.stderr
    return res.stdout


# ---------------------------------------------------------------- score fusion
def test_canonical_and_align():
    assert canonical_id("cirr:img:dev-1-0-img0") == "dev-1-0-img0"
    assert canonical_id("cirr:val:q:12060") == "12060"
    m = np.arange(6, dtype=np.float32).reshape(2, 3)
    out = align_matrix(m, ["a", "b"], ["x", "y", "z"], ["cirr:val:q:b", "a"], ["z", "x", "y"])
    assert out.tolist() == [[5, 3, 4], [2, 0, 1]]
    with pytest.raises(KeyError):
        align_matrix(m, ["a", "b"], ["x", "y", "z"], ["c"], ["x"])


def test_zscore_mask_metrics_topk():
    s = np.array([[0.9, 0.8, 0.1, 0.5], [0.2, 0.3, 0.95, 0.1]], dtype=np.float32)
    z = zscore_rows(s)
    assert np.allclose(z.mean(1), 0, atol=1e-5) and np.allclose(z.std(1), 1, atol=1e-3)
    masked = mask_columns(s, [[0], [2]])          # reference = best column -> removed
    met = cirr_metrics(masked, [1, 1], [[1, 3], [0, 1]])
    assert met["R@1"] == 1.0 and met["Rsub@1"] == 1.0 and met["Avg"] == 1.0
    assert topk_ids(masked, ["a", "b", "c", "d"], k=4)[0] == ["b", "d", "c"]


def test_qbnorm_penalises_hub():
    bank = np.array([[0.9, 0.1], [0.9, 0.2], [0.8, 0.1]], dtype=np.float32)  # column 0 is a hub
    prior = qbnorm_prior(bank, temperature=20)
    assert prior[0] > prior[1]
    s = np.array([[0.5, 0.45]], dtype=np.float32)
    assert normalize_member(s, bank, 20.0).argmax() == 1


def test_triplet_loader(tmp_path):
    (tmp_path / "images").mkdir()
    ann = [{"reference": f"images/src_{i}.jpg", "caption": f"c{i}", "target": f"images/tgt_{i}.jpg"} for i in range(10)]
    (tmp_path / "t.json").write_text(json.dumps(ann))
    cat, qs = load_triplet_dataset(tmp_path, "t.json", "mb", limit=4)
    assert len(qs) == 4 and len(cat) == 8
    assert qs[0].reference_ids[0].startswith("mb:images/src_")


# ---------------------------------------------------------------- synthetic CIRR world
def _make_cirr(root: Path, split: str, n_img: int, n_q: int, rng) -> None:
    prefix = {"val": "dev", "test1": "test1", "train": "train"}[split]
    ids = [f"{prefix}-{i}-0-img0" for i in range(n_img)]
    (root / "image_splits").mkdir(parents=True, exist_ok=True)
    (root / "captions").mkdir(parents=True, exist_ok=True)
    (root / "image_splits" / f"split.rc2.{split}.json").write_text(json.dumps({i: f"./{prefix}/{i}.png" for i in ids}))
    caps = []
    for q in range(n_q):
        ref, tgt = rng.choice(n_img, size=2, replace=False)
        others = rng.choice(n_img, size=4, replace=False).tolist()
        members = list({ids[ref], ids[tgt], *[ids[o] for o in others]})
        item = {"pairid": 1000 * (split == "test1") + q, "reference": ids[ref], "caption": f"cap {q}",
                "img_set": {"members": members}}
        if split != "test1":
            item["target_hard"] = ids[tgt]
        caps.append(item)
    (root / "captions" / f"cap.rc2.{split}.json").write_text(json.dumps(caps))


def _member(out: Path, cirr_root: Path, split_key: str, cirr_split: str, quality: float, rng) -> None:
    lay = load_cirr_layout(cirr_root, cirr_split)
    nq, ng = len(lay["query_ids"]), len(lay["gallery_ids"])
    sims = rng.normal(0, 0.1, size=(nq, ng)).astype(np.float32)
    for r, t in enumerate(lay["target_cols"]):
        if t >= 0:
            sims[r, t] += quality
    for r, cols in enumerate(lay["ref_cols"]):
        sims[r, cols] += 1.0                       # reference looks most similar: must be masked later
    bank = rng.normal(0, 0.1, size=(30, ng)).astype(np.float32)
    # Gallery in a different (Codabench-style) ID order to exercise alignment.
    perm = rng.permutation(ng)
    gids = [f"cirr:img:{lay['gallery_ids'][c]}" for c in perm]
    save_cirr_split(out, split_key, sims[:, perm], lay["query_ids"], gids, bank[:, perm])


def test_ensemble_and_submission(tmp_path):
    rng = np.random.default_rng(0)
    cirr = tmp_path / "cirr"
    _make_cirr(cirr, "val", 60, 40, rng)
    _make_cirr(cirr, "test1", 50, 30, rng)
    for name, q in (("good", 0.6), ("weak", 0.15)):
        _member(tmp_path / name, cirr, "cirr_dev", "val", q, rng)
        _member(tmp_path / name, cirr, "cirr_test1", "test1", q, rng)
    m = MemberOutputs("good", tmp_path / "good")
    sims, qids, gids, bank = m.cirr_split("cirr_dev")
    assert sims.shape == (40, 60) and bank.shape == (30, 60)

    ens = tmp_path / "ens"
    _run("scripts/eval_ensemble.py", "--members", f"good={tmp_path / 'good'}", f"weak={tmp_path / 'weak'}",
         "--cirr-root", str(cirr), "--step", "0.5", "--qbnorm-taus", "0", "20", "--out-dir", str(ens))
    best = json.loads((ens / "best_config.json").read_text())
    assert best["metrics"]["R@1"] > 0.8               # reference masked, good member dominates
    assert best["weights"]["good"] >= 0.5
    assert "good only" in (ens / "ablation.md").read_text()
    cv = json.loads((ens / "cv_results.json").read_text())
    assert cv["folds"] == 2 and sum(f["num_test"] for f in cv["per_fold"]) == 40
    assert cv["pooled_held_out"]["num_queries"] == 40
    assert cv["pooled_held_out"]["Avg"] <= best["metrics"]["Avg"] + 1e-9   # held-out never beats in-sample best
    assert "Cross-validated" in (ens / "ablation.md").read_text()


    # Codabench phase = dev queries with Codabench-style IDs.
    lay = load_cirr_layout(cirr, "val")
    phase = tmp_path / "phase"
    phase.mkdir()
    (phase / "images.csv").write_text("image_id,location\n" + "".join(
        f"cirr:img:{g},dev/{g}.png\n" for g in lay["gallery_ids"]))
    caps = json.loads((cirr / "captions" / "cap.rc2.val.json").read_text())
    (phase / "queries.csv").write_text("input_id,instruction,reference_image_id,reference_image_id_2\n" + "".join(
        f"cirr:val:q:{c['pairid']},{c['caption']},cirr:img:{c['reference']},\n" for c in caps))
    sub = tmp_path / "sub"
    _run("scripts/make_submission.py", "--config", str(ens / "best_config.json"), "--targets", "codabench",
         "cirr_test1", "--cirr-root", str(cirr), "--phase-dir", str(phase), "--out-dir", str(sub))
    rows = (sub / "codabench" / "submission.csv").read_text().splitlines()
    assert rows[0] == "input_id,image_ids" and len(rows) == 41
    first = json.loads(rows[1].split(",", 1)[1].strip('"').replace('""', '"'))
    assert f"cirr:img:{caps[0]['reference']}" not in first and len(first) == 50
    rec = json.loads((sub / "cirr_test1" / "pred_recall_test1.json").read_text())
    subset = json.loads((sub / "cirr_test1" / "pred_recall_subset_test1.json").read_text())
    assert rec["version"] == "rc2" and len(rec) == 32 and all(len(v) == 3 for k, v in subset.items() if k not in ("version", "metric"))


# ---------------------------------------------------------------- training + export on a fake feature cache
def _write_cache(cache: Path, split: str, n_img: int, n_q: int, dim: int, rng, with_targets=True, group=True):
    d = cache / split
    d.mkdir(parents=True)
    img = rng.normal(size=(n_img, dim)).astype(np.float32)
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    ids = [f"{split}-{i}" for i in range(n_img)]
    qs, txt = [], []
    for q in range(n_q):
        r, t = rng.choice(n_img, size=2, replace=False)
        tv = img[t] - 0.5 * img[r] + 0.05 * rng.normal(size=dim)
        txt.append(tv / np.linalg.norm(tv))
        grp = [ids[i] for i in rng.choice(n_img, size=5, replace=False)] + [ids[r], ids[t]] if group else []
        qs.append({"id": str(q), "refs": [ids[r]], "text": f"t{q}", "targets": [ids[t]] if with_targets else [],
                   "group": grp})
    np.save(d / "img_embs.npy", img.astype(np.float16))
    np.save(d / "txt_embs.npy", np.asarray(txt, dtype=np.float16))
    (d / "img_ids.json").write_text(json.dumps(ids))
    (d / "queries.json").write_text(json.dumps(qs))
    (d / "meta.json").write_text(json.dumps({"hf_id": "fake", "dim": dim}))


def test_train_resume_and_export(tmp_path):
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    cache, ckpt, out = tmp_path / "cache", tmp_path / "ckpt", tmp_path / "out"
    _write_cache(cache, "cirr_train", 200, 400, 32, rng)
    _write_cache(cache, "magicbrush", 100, 150, 32, rng, group=False)
    _write_cache(cache, "cirr_val", 80, 60, 32, rng)
    _write_cache(cache, "cirr_test1", 70, 40, 32, rng, with_targets=False)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text((REPO / "configs" / "p4_siglip2_so400m.yaml").read_text().replace("hidden_dim: 2048", "hidden_dim: 64"))
    common = ["--config", str(cfg), "--cache-dir", str(cache), "--ckpt-dir", str(ckpt),
              "--datasets", "cirr_train", "magicbrush", "--batch-size", "64", "--save-every-steps", "3"]
    _run("scripts/p4_train_combiner.py", *common, "--epochs", "2")
    log = [json.loads(x) for x in (ckpt / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and (ckpt / "best.pt").exists()
    # Same command with more epochs resumes is refused (different run signature) ...
    res = _proc("scripts/p4_train_combiner.py", *common, "--epochs", "3")
    assert res.returncode != 0 and "different run" in res.stderr
    # ... while re-running the identical command resumes after the last epoch (nothing left to do).
    stdout = _run("scripts/p4_train_combiner.py", *common, "--epochs", "2")
    assert "Resumed" in stdout
    # Stage 2 warm start into a new folder.
    _run("scripts/p4_train_combiner.py", "--config", str(cfg), "--cache-dir", str(cache),
         "--ckpt-dir", str(tmp_path / "ckpt2"), "--datasets", "cirr_train", "magicbrush", "--batch-size", "64",
         "--epochs", "1", "--init-from", str(ckpt / "best.pt"))

    _run("scripts/p4_export_outputs.py", "--config", str(cfg), "--cache-dir", str(cache), "--checkpoint",
         str(ckpt / "best.pt"), "--out-dir", str(out), "--splits", "cirr_val", "cirr_test1",
         "--bank-size", "50", "--profile-queries", "0")
    qids = json.loads((out / "query_ids.json").read_text())
    assert set(qids) == {"cirr_dev", "cirr_test1"}
    assert np.load(out / "sim_cirr_dev.npy").shape == (60, 80)
    assert np.load(out / "sim_qbank_cirr_test1.npy").shape == (50, 70)
    met = json.loads((out / "metrics_dev.json").read_text())["cirr_dev"]
    assert 0.0 <= met["R@1"] <= 1.0 and "Rsub@1" in met


# ---------------------------------------------------------------- LoRA merge
def test_merge_lora_linear_matches_manual(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(0)
    base_dir = tmp_path / "base"
    Qwen2ForCausalLM(cfg).save_pretrained(base_dir)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    adapters = []
    for i in range(2):
        m = AutoModelForCausalLM.from_pretrained(base_dir)
        lcfg = peft.LoraConfig(r=16, lora_alpha=32, target_modules=targets, init_lora_weights=False)
        pm = peft.get_peft_model(m, lcfg)
        d = tmp_path / f"ad{i}"
        pm.save_pretrained(d)
        adapters.append(d)

    def merged_single(ad):
        m = AutoModelForCausalLM.from_pretrained(base_dir)
        return peft.PeftModel.from_pretrained(m, str(ad)).merge_and_unload().state_dict()

    base_sd = AutoModelForCausalLM.from_pretrained(base_dir).state_dict()
    s0, s1 = merged_single(adapters[0]), merged_single(adapters[1])
    out = tmp_path / "merged"
    _run("scripts/merge_lora.py", "--base-model", str(base_dir), "--adapters", str(adapters[0]), str(adapters[1]),
         "--weights", "0.5", "0.5", "--model-class", "causal_lm", "--dtype", "float32", "--device", "cpu",
         "--out-dir", str(out))
    got = AutoModelForCausalLM.from_pretrained(out).state_dict()
    key = "model.layers.0.self_attn.q_proj.weight"
    expect = base_sd[key] + 0.5 * (s0[key] - base_sd[key]) + 0.5 * (s1[key] - base_sd[key])
    assert torch.allclose(got[key], expect, atol=1e-5)
    assert not any("lora" in k for k in got)
    info = json.loads((out / "merge_info.json").read_text())
    assert info["merged_lora_layers"] == 14

    _run("scripts/merge_lora.py", "--base-model", str(base_dir), "--adapters", str(adapters[0]), str(adapters[1]),
         "--method", "ties", "--density", "0.3", "--model-class", "causal_lm", "--dtype", "float32",
         "--device", "cpu", "--out-dir", str(tmp_path / "ties"))

    bad = tmp_path / "bad"
    m = AutoModelForCausalLM.from_pretrained(base_dir)
    peft.get_peft_model(m, peft.LoraConfig(r=8, lora_alpha=16, target_modules=targets)).save_pretrained(bad)
    res = _proc("scripts/merge_lora.py", "--base-model", str(base_dir), "--adapters", str(adapters[0]), str(bad),
                "--model-class", "causal_lm", "--device", "cpu", "--out-dir", str(tmp_path / "x"))
    assert res.returncode != 0 and "Quy tac 1" in res.stderr


def test_grouped_folds_keep_reference_together():
    from cir.fusion.score_fusion import grouped_folds, metrics_from_ranks
    groups = ["a", "a", "b", "c", "c", "c", "d"]
    f = grouped_folds(groups, 2, seed=0)
    assert f[0] == f[1] and f[3] == f[4] == f[5] and set(f) <= {0, 1}
    m = metrics_from_ranks(np.array([0, 3, -1]), np.array([0, 1, -1]), rows=np.array([0, 1]))
    assert m["R@1"] == 0.5 and m["Rsub@1"] == 0.5 and m["num_queries"] == 2


# ---------------------------------------------------------------- BLIP-ITM rerank (combos D and F)
def test_rerank_scores_keeps_first_stage_at_lambda_zero():
    from cir.rerank.blip_itm import rerank_scores, topk_candidates

    rng = np.random.default_rng(3)
    s = rng.normal(size=(5, 12))
    s[:, 0] = -np.inf                                   # masked reference
    cand = topk_candidates(s, 4)
    assert (cand != 0).all() and (np.take_along_axis(s, cand, 1)[:, :-1] >= np.take_along_axis(s, cand, 1)[:, 1:]).all()
    itm = rng.normal(size=cand.shape)
    assert (np.argsort(-rerank_scores(s, cand, itm, 0.0), 1)[:, :8] == np.argsort(-s, 1)[:, :8]).all()
    out = rerank_scores(s, cand, itm, None)             # ITM only: top-4 reordered by ITM, rest unchanged
    assert (np.argsort(-out, 1)[:, 0] == cand[np.arange(5), np.argmax(itm, 1)]).all()
    assert np.isneginf(out[:, 0]).all()


class _OracleItm:
    """Fake ITM: high score for the true target, noise otherwise (no model download)."""

    def __init__(self, targets: dict[str, str]):
        self.targets, self.calls = targets, 0

    def score(self, texts, image_paths, q_idx, img_idx):
        self.calls += 1
        rng = np.random.default_rng(0)
        hit = np.array([Path(image_paths[i]).stem == self.targets.get(texts[q]) for q, i in zip(q_idx, img_idx)])
        self.profile = {"model": "oracle", "num_pairs": int(len(q_idx))}
        return (3.0 * hit + rng.normal(0, 0.1, len(q_idx))).astype(np.float32)


def test_rerank_itm_tunes_lambda_and_writes_submission(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import rerank_itm

    rng = np.random.default_rng(1)
    cirr = tmp_path / "cirr"
    _make_cirr(cirr, "val", 60, 40, rng)
    _member(tmp_path / "weak", cirr, "cirr_dev", "val", 0.15, rng)
    caps = json.loads((cirr / "captions" / "cap.rc2.val.json").read_text())
    phase = tmp_path / "phase"
    phase.mkdir()
    lay = load_cirr_layout(cirr, "val")
    (phase / "images.csv").write_text("image_id,location\n" + "".join(f"cirr:img:{g},x\n" for g in lay["gallery_ids"]))
    (phase / "queries.csv").write_text("input_id,instruction,reference_image_id,reference_image_id_2\n" + "".join(
        f"cirr:val:q:{c['pairid']},{c['caption']},cirr:img:{c['reference']},\n" for c in caps))
    oracle = _OracleItm({c["caption"]: c["target_hard"] for c in caps})
    out = tmp_path / "rr"
    argv = ["--member", f"weak={tmp_path / 'weak'}", "--cirr-root", str(cirr), "--phase-dir", str(phase),
            "--top-k", "10", "--out-dir", str(out)]
    rerank_itm.main(argv, scorer=oracle)

    cfg = json.loads((out / "rerank_config.json").read_text())
    assert cfg["lambda"] > 0 and cfg["metrics"]["R@1"] > cfg["first_stage_metrics"]["R@1"]
    assert cfg["first_stage_metrics"]["R@10"] == cfg["metrics"]["R@10"]   # rerank only reorders the top-10
    assert sum(f["num_test"] for f in cfg["cv"]["per_fold"]) == 40
    assert "cross-validated" in (out / "ablation_rerank.md").read_text()
    rows = (out / "codabench" / "submission.csv").read_text().splitlines()
    assert rows[0] == "input_id,image_ids" and len(rows) == 41
    first = json.loads(rows[1].split(",", 1)[1].strip('"').replace('""', '"'))
    assert f"cirr:img:{caps[0]['reference']}" not in first and len(first) == 50

    rerank_itm.main(argv, scorer=oracle)                # second run reuses cached ITM scores
    assert oracle.calls == 1


def test_pinpoint_query_ids_match_official_evaluator():
    sys.path.insert(0, str(REPO / "scripts"))
    from make_submission import pinpoint_qid

    assert pinpoint_qid("query_00042") == "00042" and pinpoint_qid("7") == "00007" and pinpoint_qid("pinpoint:q:12") == "00012"
