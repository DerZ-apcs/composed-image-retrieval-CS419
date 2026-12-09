"""Evaluate CIR pipeline (single or ensemble) on CIRR and profile system resources."""

from __future__ import annotations

import argparse

from cir.data import load_cirr_corpus, load_cirr_queries
from cir.eval import SystemProfiler, evaluate_predictions
from cir.index import NumpyIndex
from cir.pipeline import build_pipeline_from_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CIR pipeline on CIRR.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--index-dir", default=None)
    parser.add_argument("--hubness-weight", type=float, default=None)
    parser.add_argument("--profile-out", default=None, help="Optional JSON path for profiler report")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.hubness_weight is not None:
        cfg.setdefault("retrieval", {})["hubness_weight"] = args.hubness_weight

    cirr_root = cfg["data"]["cirr_root"]
    catalog = load_cirr_corpus(cirr_root, split=args.split)
    queries = load_cirr_queries(cirr_root, split=args.split)

    index = None
    if "ensemble" not in cfg:
        hub_w = float(cfg.get("retrieval", {}).get("hubness_weight", 0.0))
        index = NumpyIndex.load(args.index_dir or cfg["data"]["index_dir"], hubness_weight=hub_w)

    pipeline = build_pipeline_from_config(cfg, index, load_models=True)
    top_k = int(cfg.get("retrieval", {}).get("top_k", 50))

    with SystemProfiler(models=pipeline.get_models_dict()) as prof:
        predictions, avg_ms = pipeline.retrieve_batch(queries, catalog=catalog, top_k=top_k)

    report = prof.build_report(num_queries=len(queries), enforce_budget=True)
    if args.profile_out:
        report.save(args.profile_out)

    ground_truth = {q.query_id: q.target_ids for q in queries if q.target_ids}
    metrics = evaluate_predictions(predictions, ground_truth)

    print(
        f"Evaluated {len(ground_truth)} queries | avg={avg_ms:.2f} ms/query | "
        f"peak_ram={report.peak_ram_mb:.1f} MB | peak_vram={report.peak_vram_mb:.1f} MB | "
        f"params={report.parameter_counts['total']:,}"
    )
    for name, val in metrics.items():
        print(f"  {name}: {val:.4f}")


if __name__ == "__main__":
    main()
