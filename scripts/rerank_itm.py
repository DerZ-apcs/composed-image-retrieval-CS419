"""BLIP-ITM stage-2 rerank of a first-stage top-K on CIRR dev, lambda tuned on dev, Codabench submission.

First stage, one of:
  --config ENS/best_config.json   ensemble from eval_ensemble.py (combo F)
  --member p4=OUT_DIR             a single member's outputs, weight 1, no QB-Norm (combo D)

Writes to --out-dir:
  itm_cirr_dev.npz        ITM log-probabilities of the top-K pairs (reused when the top-K is unchanged)
  results.csv             metrics per lambda (lambda=0 is the first stage, "itm_only" is ITM alone)
  rerank_config.json      chosen lambda, metrics, cross-validated estimate, Quy tắc 4 profile
  ablation_rerank.md      first stage vs reranked vs cross-validated
  codabench/submission.csv + submission.zip   (if the Codabench phase folder exists)

The Codabench phase queries are CIRR dev, so lambda is chosen on the same queries it is scored on;
the 2-fold cross-validated row (grouped by reference image) is the honest estimate for the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_submission import fuse_cirr, read_codabench_phase  # noqa: E402

from cir.data import load_cirr_layout  # noqa: E402
from cir.data.cirr import load_cirr_corpus, load_cirr_queries  # noqa: E402
from cir.eval import export_codabench_submission  # noqa: E402
from cir.eval.outputs import MemberOutputs  # noqa: E402
from cir.fusion.score_fusion import (  # noqa: E402
    canonical_id,
    grouped_folds,
    mask_columns,
    metrics_from_ranks,
    subset_ranks,
    target_ranks,
)
from cir.rerank.blip_itm import DEFAULT_ITM_MODEL, rerank_scores, topk_candidates  # noqa: E402

LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="best_config.json from eval_ensemble.py")
    src.add_argument("--member", help="name=dir: one member's outputs as the first stage")
    p.add_argument("--cirr-root", default="data/cirr")
    p.add_argument("--phase-dir", default=None, help="Default: <cirr-root>/codabench/public-inputs")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--model", default=DEFAULT_ITM_MODEL)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    p.add_argument("--objective", default="Avg")
    p.add_argument("--cv-folds", type=int, default=2)
    p.add_argument("--cv-seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    return p.parse_args(argv)


def first_stage(args, q_order, g_order):
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        weights = {k: float(v) for k, v in cfg["weights"].items()}
        dirs, tau = dict(cfg["members"]), float(cfg.get("qbnorm_tau", 0.0))
        desc = {"type": "ensemble", "config": str(args.config), "weights": weights, "qbnorm_tau": tau}
    else:
        name, d = args.member.split("=", 1)
        dirs, weights, tau = {name: d}, {name: 1.0}, 0.0
        desc = {"type": "member", "member": name, "dir": d}
    members = {n: MemberOutputs(n, p) for n, p in dirs.items() if weights.get(n, 0.0) > 0}
    return fuse_cirr(members, weights, tau, "cirr_dev", q_order, g_order), desc


def main(argv=None, scorer=None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lay = load_cirr_layout(args.cirr_root, "val")
    q_order, g_order = lay["query_ids"], lay["gallery_ids"]
    ref_cols, tgt_cols, sub_cols = lay["ref_cols"], lay["target_cols"], lay["subset_cols"]
    fused, stage1 = first_stage(args, q_order, g_order)
    fused = mask_columns(fused, ref_cols)
    cand = topk_candidates(fused, args.top_k)
    print(f"First stage {stage1['type']}: {fused.shape}, top-{cand.shape[1]} candidates")

    cache = out_dir / "itm_cirr_dev.npz"
    itm, profile = None, None
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if (z["cand"].shape == cand.shape and np.array_equal(z["cand"], cand)
                and list(z["query_ids"]) == list(q_order) and str(z["model"]) == args.model):
            itm = z["itm"]
            profile = json.loads(str(z["profile"]))
            print(f"Reusing ITM scores from {cache}")
    if itm is None:
        if scorer is None:
            from cir.rerank.blip_itm import BlipItmScorer
            scorer = BlipItmScorer(args.model, batch_size=args.batch_size)
        texts = {q.query_id: q.modification_text for q in load_cirr_queries(args.cirr_root, "val")}
        catalog = load_cirr_corpus(args.cirr_root, "val")
        used = np.unique(cand)
        local = {int(c): i for i, c in enumerate(used)}
        paths = [catalog.get_path(g_order[c]) for c in used]
        q_idx = np.repeat(np.arange(len(q_order)), cand.shape[1])
        img_idx = np.array([local[int(c)] for c in cand.ravel()], dtype=np.int64)
        itm = scorer.score([texts[q] for q in q_order], paths, q_idx, img_idx).reshape(cand.shape)
        profile = getattr(scorer, "profile", {}) or {}
        np.savez(cache, cand=cand, itm=itm, query_ids=np.array(q_order), model=np.array(args.model),
                 profile=np.array(json.dumps(profile)))
        print(f"ITM scored {itm.size} pairs; profile {profile}")

    settings = [*[float(x) for x in args.lambdas], None]   # None = ITM only
    rows, ranks = [], []
    for lam in settings:
        final = rerank_scores(fused, cand, itm, lam)
        tr, sr = target_ranks(final, tgt_cols), subset_ranks(final, tgt_cols, sub_cols)
        ranks.append((tr, sr))
        rows.append({"lambda": "itm_only" if lam is None else lam, **metrics_from_ranks(tr, sr)})
    obj = args.objective
    tunable = [i for i, s in enumerate(settings) if s is not None]
    best_i = max(tunable, key=lambda i: rows[i][obj])
    base_i = settings.index(0.0) if 0.0 in settings else None

    cv = None
    if args.cv_folds and args.cv_folds > 1:
        folds = grouped_folds([tuple(r) for r in ref_cols], args.cv_folds, args.cv_seed)
        held_t, held_s = np.empty(len(q_order), dtype=np.int64), np.empty(len(q_order), dtype=np.int64)
        per_fold = []
        for f in range(args.cv_folds):
            fit, test = np.where(folds != f)[0], np.where(folds == f)[0]
            pick = max(tunable, key=lambda i: metrics_from_ranks(ranks[i][0][fit], ranks[i][1][fit])[obj])
            held_t[test], held_s[test] = ranks[pick][0][test], ranks[pick][1][test]
            per_fold.append({"fold": f, "num_fit": int(len(fit)), "num_test": int(len(test)),
                             "lambda": settings[pick], "test": metrics_from_ranks(ranks[pick][0][test], ranks[pick][1][test])})
        cv = {"folds": args.cv_folds, "seed": args.cv_seed, "group_by": "reference image", "objective": obj,
              "pooled_held_out": metrics_from_ranks(held_t, held_s), "per_fold": per_fold}

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best_lam = settings[best_i]
    cfg = {"first_stage": stage1, "model": args.model, "top_k": int(cand.shape[1]), "lambda": best_lam,
           "objective": obj, "metrics": rows[best_i], "first_stage_metrics": rows[base_i] if base_i is not None else None,
           "itm_only_metrics": rows[-1], "cv": cv, "profile": profile}
    (out_dir / "rerank_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    cols = ["R@1", "R@5", "R@10", "R@50", "Rsub@1", "Rsub@2", "Rsub@3", "Avg"]

    def line(name, met):
        return f"| {name} | " + " | ".join(f"{100 * met[c]:.2f}" for c in cols) + " |"

    md = [f"# BLIP-ITM rerank of top-{cand.shape[1]} on CIRR dev ({stage1['type']})", "",
          "| Setting | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    if base_i is not None:
        md.append(line("First stage (lambda = 0)", rows[base_i]))
    md.append(line("ITM only", rows[-1]))
    md.append(line(f"Reranked, best lambda = {best_lam} (in-sample)", rows[best_i]))
    if cv:
        md.append(line(f"Reranked, {cv['folds']}-fold cross-validated (held-out)", cv["pooled_held_out"]))
    (out_dir / "ablation_rerank.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    phase = Path(args.phase_dir) if args.phase_dir else Path(args.cirr_root) / "codabench" / "public-inputs"
    if (phase / "queries.csv").exists():
        final = rerank_scores(fused, cand, itm, best_lam)
        pq, pg, _ = read_codabench_phase(phase)
        row_of = {canonical_id(q): i for i, q in enumerate(q_order)}
        pg_of = {canonical_id(g): g for g in pg}
        k = min(50, final.shape[1])
        preds = {}
        for q in pq:
            r = row_of[canonical_id(q)]
            order = np.argsort(-final[r], kind="stable")
            preds[q] = [pg_of[canonical_id(g_order[c])] for c in order if np.isfinite(final[r, c])][:k]
        csv_path, zip_path = export_codabench_submission(
            preds, query_order=pq, csv_path=out_dir / "codabench" / "submission.csv",
            zip_path=out_dir / "codabench" / "submission.zip", allowed_gallery_ids=pg, top_k=k)
        print(f"[codabench] wrote {csv_path} and {zip_path} (lambda = {best_lam})")
    else:
        print(f"[codabench] no phase folder at {phase}: submission skipped")


if __name__ == "__main__":
    main()
