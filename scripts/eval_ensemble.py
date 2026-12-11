"""Grid-search ensemble weights + QB-Norm temperature on CIRR dev from the members' sim_*.npy files.

Pipeline per member: align to CIRR dev order -> Z-score rows -> (optional) QB-Norm with the
member's own TRAIN-query bank -> weighted sum over members -> mask reference image(s) -> metrics.

Example:
    python scripts/eval_ensemble.py --cirr-root data/cirr \
        --members p4=$OUT/p4_siglip2_combiner p3=$OUT/p3_bge_ip2p gme=$OUT/gme_merged_p1_p2 \
        --step 0.1 --qbnorm-taus 0 10 20 50 --out-dir $OUT/ensemble

group_ids (img_set) are used ONLY to report Recall_subset@K, never to build the submission.

Because the weights are picked on the same dev queries they are scored on, the best grid row is an
optimistic number. ``--cv-folds K`` (default 2) also reports a cross-validated estimate: queries are
split into K folds by reference image, weights + tau are picked on K-1 folds and scored on the held-out
fold, and the held-out ranks are pooled. It does not change best_config.json or the submission.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cir.data import load_cirr_layout
from cir.eval.outputs import MemberOutputs
from cir.fusion.score_fusion import (
    align_columns,
    align_matrix,
    grouped_folds,
    mask_columns,
    metrics_from_ranks,
    normalize_member,
    subset_ranks,
    target_ranks,
    weighted_sum,
)


def simplex_grid(n: int, step: float) -> list[tuple[float, ...]]:
    """All weight vectors with entries in {0, step, ..., 1} summing to 1."""
    units = int(round(1.0 / step))
    out = []
    for combo in itertools.product(range(units + 1), repeat=n):
        if sum(combo) == units:
            out.append(tuple(round(c / units, 6) for c in combo))
    return out


def parse_members(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        if "=" not in it:
            raise ValueError(f"--members entries must be name=dir, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def load_member_split(m: MemberOutputs, split: str, q_order, g_order):
    sims, qids, gids, bank = m.cirr_split(split)
    aligned = align_matrix(sims, qids, gids, q_order, g_order)
    bank_al = align_columns(bank, gids, g_order) if bank is not None else None
    return aligned, bank_al


def main() -> None:
    p = argparse.ArgumentParser(description="Ensemble grid search on CIRR dev.")
    p.add_argument("--members", nargs="+", required=True, help="name=output_dir ...")
    p.add_argument("--cirr-root", required=True)
    p.add_argument("--split", default="cirr_dev")
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--qbnorm-taus", nargs="+", type=float, default=[0.0, 10.0, 20.0, 50.0])
    p.add_argument("--objective", default="Avg", help="Metric to maximise: Avg | R@1 | R@5 | Rsub@1 ...")
    p.add_argument("--cv-folds", type=int, default=2, help="Cross-validated estimate for the report (0/1 = off)")
    p.add_argument("--cv-seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    members = parse_members(args.members)
    layout = load_cirr_layout(args.cirr_root, "val" if args.split == "cirr_dev" else "test1")
    q_order, g_order = layout["query_ids"], layout["gallery_ids"]
    names = list(members)

    norm: dict[tuple[str, float], np.ndarray] = {}
    usable_taus = list(args.qbnorm_taus)
    for name in names:
        m = MemberOutputs(name, members[name])
        sims, bank = load_member_split(m, args.split, q_order, g_order)
        if bank is None and any(t > 0 for t in usable_taus):
            print(f"[{name}] has no sim_qbank_{args.split}.npy -> QB-Norm disabled for the grid")
            usable_taus = [t for t in usable_taus if t <= 0] or [0.0]
        for tau in args.qbnorm_taus:
            if tau > 0 and bank is None:
                continue
            norm[(name, tau)] = normalize_member(sims, bank, tau)
        print(f"[{name}] loaded {sims.shape}" + (f", bank {bank.shape}" if bank is not None else ""))

    ref_cols, tgt_cols, sub_cols = layout["ref_cols"], layout["target_cols"], layout["subset_cols"]

    def evaluate(weights: tuple[float, ...], tau: float) -> tuple[np.ndarray, np.ndarray]:
        mats = [norm[(n, tau)] for n, w in zip(names, weights) if w > 0]
        ws = [w for w in weights if w > 0]
        fused = mask_columns(weighted_sum(mats, ws), ref_cols)
        return target_ranks(fused, tgt_cols), subset_ranks(fused, tgt_cols, sub_cols)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    ranks: list[tuple[np.ndarray, np.ndarray]] = []
    grid = simplex_grid(len(names), args.step)
    t0 = perf_counter()
    print(f"Grid: {len(grid)} weight vectors x {len(usable_taus)} QB-Norm settings")
    for tau in usable_taus:
        for w in grid:
            tr, sr = evaluate(w, tau)
            ranks.append((tr, sr))
            met = metrics_from_ranks(tr, sr)
            rows.append({**{f"w_{n}": wi for n, wi in zip(names, w)}, "qbnorm_tau": tau, **met, "_i": len(rows)})
    print(f"Grid done in {perf_counter() - t0:.0f}s")

    obj = args.objective
    cv = None
    if args.cv_folds and args.cv_folds > 1:
        folds = grouped_folds([tuple(r) for r in ref_cols], args.cv_folds, args.cv_seed)
        held_t = np.full(len(q_order), -1, dtype=np.int64)
        held_s = np.full(len(q_order), -1, dtype=np.int64)
        per_fold = []
        for k in range(args.cv_folds):
            fit_rows, test_rows = np.where(folds != k)[0], np.where(folds == k)[0]
            scored = [(metrics_from_ranks(*ranks[r["_i"]], rows=fit_rows).get(obj, float("-inf")), r) for r in rows]
            fit_score, chosen = max(scored, key=lambda x: x[0])
            tr, sr = ranks[chosen["_i"]]
            held_t[test_rows], held_s[test_rows] = tr[test_rows], sr[test_rows]
            test_met = metrics_from_ranks(tr, sr, rows=test_rows)
            per_fold.append({
                "fold": k, "num_fit": int(len(fit_rows)), "num_test": int(len(test_rows)),
                "weights": {n: chosen[f"w_{n}"] for n in names}, "qbnorm_tau": chosen["qbnorm_tau"],
                f"fit_{obj}": fit_score, "test": test_met,
            })
        cv = {"folds": args.cv_folds, "seed": args.cv_seed, "group_by": "reference image",
              "objective": obj, "pooled_held_out": metrics_from_ranks(held_t, held_s), "per_fold": per_fold}
        (Path(args.out_dir) / "cv_results.json").parent.mkdir(parents=True, exist_ok=True)
        (Path(args.out_dir) / "cv_results.json").write_text(json.dumps(cv, indent=2), encoding="utf-8")
    for r in rows:
        r.pop("_i", None)

    rows.sort(key=lambda r: r.get(obj, float("-inf")), reverse=True)
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best = rows[0]
    best_cfg = {
        "split": args.split,
        "objective": obj,
        "members": members,
        "weights": {n: best[f"w_{n}"] for n in names},
        "qbnorm_tau": best["qbnorm_tau"],
        "normalize": "zscore",
        "metrics": {k: v for k, v in best.items() if not k.startswith("w_") and k != "qbnorm_tau"},
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")

    # Ablation table: each member alone (with / without QB-Norm) and the best ensembles.
    def pick(pred):
        cands = [r for r in rows if pred(r)]
        return cands[0] if cands else None

    lines = ["| Setting | QB-Norm tau | R@1 | R@5 | R@10 | R@50 | Rsub@1 | Rsub@2 | Rsub@3 | Avg |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def fmt(label, r):
        if r is None:
            return
        vals = " | ".join(f"{100 * r.get(k, float('nan')):.2f}" for k in
                          ("R@1", "R@5", "R@10", "R@50", "Rsub@1", "Rsub@2", "Rsub@3", "Avg"))
        tau = r["qbnorm_tau"]
        lines.append(f"| {label} | {tau if isinstance(tau, str) else format(tau, 'g')} | {vals} |")

    for n in names:
        fmt(f"{n} only", pick(lambda r, n=n: r[f"w_{n}"] == 1.0 and r["qbnorm_tau"] == 0))
        if any(t > 0 for t in usable_taus):
            fmt(f"{n} only + QB-Norm", pick(lambda r, n=n: r[f"w_{n}"] == 1.0 and r["qbnorm_tau"] > 0))
    if len(names) > 1:
        fmt("Best ensemble, no QB-Norm", pick(lambda r: r["qbnorm_tau"] == 0))
        fmt("Best ensemble + QB-Norm", pick(lambda r: r["qbnorm_tau"] > 0))
    if cv is not None:
        r = {**cv["pooled_held_out"], "qbnorm_tau": "per fold"}
        fmt(f"Cross-validated ({cv['folds']}-fold, held-out)", r)
    ablation = "\n".join(lines)
    (out_dir / "ablation.md").write_text(
        f"# CIRR {args.split} ablation (objective {obj})\n\n{ablation}\n\n"
        f"Best: weights {best_cfg['weights']}, QB-Norm tau {best_cfg['qbnorm_tau']}\n",
        encoding="utf-8",
    )
    print(ablation)
    print(f"\nBest {obj}={best[obj]:.4f} weights={best_cfg['weights']} tau={best_cfg['qbnorm_tau']}")
    if cv is not None:
        gap = best[obj] - cv["pooled_held_out"].get(obj, float("nan"))
        print(f"Cross-validated {obj}={cv['pooled_held_out'].get(obj, float('nan')):.4f} "
              f"(in-sample best is {gap:+.4f} higher) -> {out_dir}/cv_results.json")
    print(f"Wrote {out_dir}/results.csv, best_config.json, ablation.md")


if __name__ == "__main__":
    main()
