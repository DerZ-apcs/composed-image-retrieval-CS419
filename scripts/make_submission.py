"""Build submission files from the members' outputs + best_config.json (from eval_ensemble.py).

Targets:
  codabench   CS419 Codabench phase folder (images.csv + queries.csv) -> submission.csv + root ZIP
              (the phase is matched to the members' cirr_dev or cirr_test1 matrices by ID coverage)
  cirr_test1  official CIRR test-server JSONs (recall top-50 and recall_subset top-3)
  pinpoint    official PinPoint results JSON {"00001": {"retrieved_items": [...top-50]}} from the members' PinPoint embeddings

Example:
    python scripts/make_submission.py --config $OUT/ensemble/best_config.json \
        --targets codabench cirr_test1 --cirr-root data/cirr --out-dir $DRIVE/submissions/p4_ensemble_v1
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cir.data import load_cirr_layout
from cir.eval import export_codabench_submission
from cir.eval.outputs import MemberOutputs
from cir.fusion.score_fusion import (
    align_columns,
    align_matrix,
    canonical_id,
    mask_columns,
    normalize_member,
    topk_ids,
    weighted_sum,
)


def fuse_cirr(members: dict[str, MemberOutputs], weights: dict[str, float], tau: float,
              split: str, q_order: list[str], g_order: list[str]) -> np.ndarray:
    mats, ws = [], []
    for name, m in members.items():
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        sims, qids, gids, bank = m.cirr_split(split)
        aligned = align_matrix(sims, qids, gids, q_order, g_order)
        bank_al = align_columns(bank, gids, g_order) if (bank is not None and tau > 0) else None
        mats.append(normalize_member(aligned, bank_al, tau))
        ws.append(w)
    if not mats:
        raise ValueError("All ensemble weights are zero")
    return weighted_sum(mats, ws)


def read_codabench_phase(phase_dir: Path) -> tuple[list[str], list[str], list[list[str]]]:
    with (phase_dir / "images.csv").open(encoding="utf-8-sig", newline="") as fh:
        gallery = [r["image_id"].strip() for r in csv.DictReader(fh)]
    qids, refs = [], []
    with (phase_dir / "queries.csv").open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            qids.append(r["input_id"].strip())
            rr = [(r.get(k) or "").strip() for k in ("reference_image_id", "reference_image_id_2")]
            refs.append([x for x in rr if x and x.lower() not in ("none", "null", "nan")])
    return qids, gallery, refs


def pick_split_for(members: dict[str, MemberOutputs], q_canon: set[str]) -> str:
    m = next(iter(members.values()))
    for split in ("cirr_dev", "cirr_test1"):
        if not m.has_split(split):
            continue
        _, qids, _, _ = m.cirr_split(split)
        if q_canon <= {canonical_id(x) for x in qids}:
            return split
    raise ValueError("Codabench queries are not covered by cirr_dev or cirr_test1 outputs of the members")


def make_codabench(members, weights, tau, phase_dir: Path, out_dir: Path, top_k: int) -> None:
    qids, gallery, refs = read_codabench_phase(phase_dir)
    split = pick_split_for(members, {canonical_id(q) for q in qids})
    print(f"[codabench] {len(qids)} queries, {len(gallery)} gallery images -> using members' {split}")
    fused = fuse_cirr(members, weights, tau, split, qids, gallery)
    col = {g: i for i, g in enumerate(gallery)}
    fused = mask_columns(fused, [[col.get(r, -1) for r in rr] for rr in refs])
    ranked = topk_ids(fused, gallery, k=top_k)
    preds = dict(zip(qids, ranked))
    csv_path, zip_path = export_codabench_submission(
        preds, query_order=qids, csv_path=out_dir / "codabench" / "submission.csv",
        zip_path=out_dir / "codabench" / "submission.zip", allowed_gallery_ids=gallery, top_k=top_k)
    print(f"[codabench] wrote {csv_path} and {zip_path} (validated)")


def make_cirr_test1(members, weights, tau, cirr_root: str, out_dir: Path) -> None:
    lay = load_cirr_layout(cirr_root, "test1")
    q, g = lay["query_ids"], lay["gallery_ids"]
    fused = mask_columns(fuse_cirr(members, weights, tau, "cirr_test1", q, g), lay["ref_cols"])
    top50 = topk_ids(fused, g, k=50)
    recall = {"version": "rc2", "metric": "recall", **{qid: ids for qid, ids in zip(q, top50)}}
    subset = {"version": "rc2", "metric": "recall_subset"}
    for r, (qid, cols) in enumerate(zip(q, lay["subset_cols"])):
        order = sorted(cols, key=lambda c: -fused[r, c])[:3]
        subset[qid] = [g[c] for c in order]
    d = out_dir / "cirr_test1"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pred_recall_test1.json").write_text(json.dumps(recall), encoding="utf-8")
    (d / "pred_recall_subset_test1.json").write_text(json.dumps(subset), encoding="utf-8")
    print(f"[cirr_test1] wrote {d}/pred_recall_test1.json and pred_recall_subset_test1.json")


def make_pinpoint(members, weights, tau, pinpoint_root: str | None, out_dir: Path, top_k: int) -> None:
    mats, ws, q_order, g_order = [], [], None, None
    for name, m in members.items():
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        if not m.has_split("pinpoint"):
            raise FileNotFoundError(f"[{name}] has no PinPoint embeddings")
        qe, ge, qids, gids, bank = m.pinpoint()
        if q_order is None:
            q_order, g_order = qids, gids
        raw = qe @ ge.T
        have = {canonical_id(x) for x in gids}
        gone = [x for x in g_order if canonical_id(x) not in have]
        if gone:   # member thiếu vài ảnh gallery (vd. P3: 109596 vs 109598): điền điểm trung bình hàng -> trung tính sau Z-score
            print(f"[pinpoint] [{name}] thiếu {len(gone)} ảnh gallery, điền điểm trung bình: {gone[:5]}")
            raw = np.concatenate([raw, np.repeat(raw.mean(axis=1, keepdims=True), len(gone), axis=1)], axis=1)
            gids = list(gids) + gone
            bank = None   # bank cũng không có các cột này; tắt QB-Norm cho member này
        sims = align_matrix(raw, qids, gids, q_order, g_order)
        bank_sims = align_columns(bank @ ge.T, gids, g_order) if (bank is not None and tau > 0) else None
        mats.append(normalize_member(sims, bank_sims, tau))
        ws.append(w)
    fused = weighted_sum(mats, ws)
    if pinpoint_root:
        from cir.data import load_pinpoint_queries

        refs = {q.query_id: q.reference_ids for q in load_pinpoint_queries(pinpoint_root)}
        col = {canonical_id(gid): i for i, gid in enumerate(g_order)}
        fused = mask_columns(fused, [[col.get(canonical_id(r), -1) for r in refs.get(qid, [])] for qid in q_order])
    else:
        print("[pinpoint] WARNING: --pinpoint-root not given, reference images are not excluded")
    # Official PinPoint format (pinpoint-dataset/evaluate.py): {"00001": {"retrieved_items": [signature, ...]}}
    preds = {pinpoint_qid(q): {"retrieved_items": [canonical_id(x) for x in ids]}
             for q, ids in zip(q_order, topk_ids(fused, g_order, k=top_k))}
    d = out_dir / "pinpoint"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pinpoint_results.json").write_text(json.dumps(preds), encoding="utf-8")
    print(f"[pinpoint] wrote {d}/pinpoint_results.json ({len(preds)} queries); score it with "
          f"python evaluate.py --results {d}/pinpoint_results.json (in the pinpoint-dataset repo)")


def pinpoint_qid(raw: str) -> str:
    """``query_00042`` / ``42`` -> ``00042`` (same rule as pinpoint-dataset utils.normalize_query_id)."""
    digits = "".join(ch for ch in canonical_id(raw) if ch.isdigit())
    return digits.zfill(5) if digits else str(raw)


def main() -> None:
    p = argparse.ArgumentParser(description="Make CS419 submission files from ensemble outputs.")
    p.add_argument("--config", required=True, help="best_config.json from eval_ensemble.py")
    p.add_argument("--members", nargs="*", default=[], help="Override member dirs: name=dir")
    p.add_argument("--targets", nargs="+", default=["codabench"], choices=["codabench", "cirr_test1", "pinpoint"])
    p.add_argument("--cirr-root", default="data/cirr")
    p.add_argument("--phase-dir", default=None, help="Default: <cirr-root>/codabench/public-inputs")
    p.add_argument("--pinpoint-root", default=None)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    dirs = dict(cfg["members"])
    for item in args.members:
        k, v = item.split("=", 1)
        dirs[k] = v
    weights = {k: float(v) for k, v in cfg["weights"].items()}
    tau = float(cfg.get("qbnorm_tau", 0.0))
    members = {n: MemberOutputs(n, d) for n, d in dirs.items() if weights.get(n, 0.0) > 0}
    print(f"Members {list(members)} weights {weights} QB-Norm tau {tau}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ensemble_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if "codabench" in args.targets:
        phase = Path(args.phase_dir) if args.phase_dir else Path(args.cirr_root) / "codabench" / "public-inputs"
        make_codabench(members, weights, tau, phase, out_dir, args.top_k)
    if "cirr_test1" in args.targets:
        make_cirr_test1(members, weights, tau, args.cirr_root, out_dir)
    if "pinpoint" in args.targets:
        make_pinpoint(members, weights, tau, args.pinpoint_root, out_dir, args.top_k)


if __name__ == "__main__":
    main()
