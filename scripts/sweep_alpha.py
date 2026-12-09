"""Sweep explicit fusion (method x alpha) on a CIRR split with one text-encoding pass.

Reference vectors come from the prebuilt gallery index and modification texts
are encoded once, so each (method, alpha) costs only composition + search.
alpha = weight of the reference image (1.0 = image only, 0.0 = text only).

Example:
    python scripts/sweep_alpha.py --index-dir artifacts/index/cirr_val \
        --output artifacts/sweeps/cirr_val_alpha.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from cir.data import load_cirr_queries
from cir.eval import DEFAULT_KS, evaluate_predictions, overall_score
from cir.fusion import compose_query_embedding
from cir.index import NumpyIndex
from cir.pipeline import build_encoder_from_config, load_config


def _parse_floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep fusion method/alpha on CIRR.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--methods", default="slerp,weighted_sum")
    parser.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.0")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", default=None, help="Optional CSV with one row per config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    queries = load_cirr_queries(cfg["data"]["cirr_root"], split=args.split)
    queries = [q for q in queries if q.target_ids]
    index = NumpyIndex.load(args.index_dir)
    encoder = build_encoder_from_config(cfg).load()

    texts = [q.modification_text for q in queries]
    text_vecs = np.concatenate(
        [encoder.encode(texts[i : i + args.batch_size]).vecs
         for i in range(0, len(texts), args.batch_size)],
        axis=0,
    )
    ref_vecs = [index.mat[[index.id_to_row[r] for r in q.reference_ids]] for q in queries]
    gt = {q.query_id: q.target_ids for q in queries}

    rows: list[dict[str, float | str]] = []
    for method in args.methods.split(","):
        for alpha in _parse_floats(args.alphas):
            preds: dict[str, list[str]] = {}
            for q, rv, tv in zip(queries, ref_vecs, text_vecs):
                qv = compose_query_embedding(rv, tv, method=method, alpha=alpha)
                ids, _ = index.search_ids(qv, k=args.top_k, exclude_ids=q.reference_ids)
                preds[q.query_id] = ids
            m = evaluate_predictions(preds, gt)
            m.update(overall_score(m))
            row: dict[str, float | str] = {"method": method, "alpha": alpha, **m}
            rows.append(row)
            print(
                f"{method:>12} a={alpha:.2f} | overall={m['overall']:.4f} "
                + " ".join(f"R@{k}={m[f'Recall@{k}']:.3f}" for k in DEFAULT_KS)
            )

    best = max(rows, key=lambda r: float(r["overall"]))
    print(f"\nBest: method={best['method']} alpha={best['alpha']} overall={float(best['overall']):.4f}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
