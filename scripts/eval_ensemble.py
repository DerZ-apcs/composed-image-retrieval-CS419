"""Grid-search ensemble weights + QB-Norm temperature on CIRR dev from the members' sim_*.npy files.

Pipeline per member: align to CIRR dev order -> Z-score rows -> (optional) QB-Norm with the
member's own TRAIN-query bank -> weighted sum over members -> mask reference image(s) -> metrics.

Example:
    python scripts/eval_ensemble.py --cirr-root data/cirr \
        --members p4=$OUT/p4_siglip2_combiner p3=$OUT/p3_bge_ip2p gme=$OUT/gme_merged_p1_p2 \
        --step 0.1 --qbnorm-taus 0 10 20 50 --out-dir $OUT/ensemble

group_ids (img_set) are used ONLY to report Recall_subset@K, never to build the submission.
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
    cirr_metrics,
    mask_columns,
    normalize_member,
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

    def evaluate(weights: tuple[float, ...], tau: float) -> dict[str, float]:
        mats = [norm[(n, tau)] for n, w in zip(names, weights) if w > 0]
        ws = [w for w in weights if w > 0]
        fused = mask_columns(weighted_sum(mats, ws), ref_cols)
        return cirr_metrics(fused, tgt_cols, sub_cols)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    grid = simplex_grid(len(names), args.step)
    t0 = perf_counter()
    print(f"Grid: {len(grid)} weight vectors x {len(usable_taus)} QB-Norm settings")
    for tau in usable_taus:
        for w in grid:
            met = evaluate(w, tau)
            rows.append({**{f"w_{n}": wi for n, wi in zip(names, w)}, "qbnorm_tau": tau, **met})
    print(f"Grid done in {perf_counter() - t0:.0f}s")

    obj = args.objective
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
        lines.append(f"| {label} | {r['qbnorm_tau']:g} | {vals} |")

    for n in names:
        fmt(f"{n} only", pick(lambda r, n=n: r[f"w_{n}"] == 1.0 and r["qbnorm_tau"] == 0))
        if any(t > 0 for t in usable_taus):
            fmt(f"{n} only + QB-Norm", pick(lambda r, n=n: r[f"w_{n}"] == 1.0 and r["qbnorm_tau"] > 0))
    if len(names) > 1:
        fmt("Best ensemble, no QB-Norm", pick(lambda r: r["qbnorm_tau"] == 0))
        fmt("Best ensemble + QB-Norm", pick(lambda r: r["qbnorm_tau"] > 0))
    ablation = "\n".join(lines)
    (out_dir / "ablation.md").write_text(
        f"# CIRR {args.split} ablation (objective {obj})\n\n{ablation}\n\n"
        f"Best: weights {best_cfg['weights']}, QB-Norm tau {best_cfg['qbnorm_tau']}\n",
        encoding="utf-8",
    )
    print(ablation)
    print(f"\nBest {obj}={best[obj]:.4f} weights={best_cfg['weights']} tau={best_cfg['qbnorm_tau']}")
    print(f"Wrote {out_dir}/results.csv, best_config.json, ablation.md")


if __name__ == "__main__":
    main()
