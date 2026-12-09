"""Evaluate CIR pipeline on CIRR (mAP@K, Recall@K) and profile system resources."""

from __future__ import annotations

import argparse

from cir.data import load_cirr_corpus, load_cirr_queries
from cir.eval import SystemProfiler, evaluate_predictions
from cir.index import NumpyIndex
from cir.pipeline import build_pipeline_from_config, load_config

import csv, json, shutil, subprocess, datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CIR pipeline on CIRR.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--index-dir", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset", default="cirr", choices=["cirr", "pinpoint"])
    parser.add_argument("--fusion-mode", default=None)  # image_only / text_only / slerp ...
    parser.add_argument("--profile-out", default=None, help="Optional JSON path for profiler report")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cirr_root = cfg["data"]["cirr_root"]
    catalog = load_cirr_corpus(cirr_root, split=args.split)
    queries = load_cirr_queries(cirr_root, split=args.split)
    index = NumpyIndex.load(args.index_dir or cfg["data"]["index_dir"])

    pipeline = build_pipeline_from_config(cfg, index, load_models=True)
    top_k = int(cfg.get("retrieval", {}).get("top_k", 50))

    models = {
        "encoder": pipeline.encoder,
        "combiner": pipeline.combiner,
        "reranker": pipeline.reranker,
    }
    with SystemProfiler(models=models) as prof:
        predictions, avg_ms = pipeline.retrieve_batch(queries, catalog=catalog, top_k=top_k)

    report = prof.build_report(num_queries=len(queries), enforce_budget=True)
    if args.profile_out:
        report.save(args.profile_out)

    ground_truth = {q.query_id: q.target_ids for q in queries if q.target_ids}
    if not ground_truth: 
        raise SystemExit("No labelled queries in this split")
    metrics = evaluate_predictions(predictions, ground_truth)
    fusion_mode = args.fusion_mode or fusion_cfg.get("method", "slerp") 

    out = Path("outputs") / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    record = {
        "run_id": args.run_id, "config": args.config, "split": args.split,
        "git_commit": commit, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_queries": len(ground_truth), "avg_latency_ms": avg_ms, "metrics": metrics,
    }
    (out / "metrics.json").write_text(json.dumps(record, indent=2))
    shutil.copy(args.config, out / "config.yaml")
    (out / "predictions.json").write_text(json.dumps(predictions))  # adjust if not serializable

    results = Path("experiments/results.csv")
    results.parent.mkdir(parents=True, exist_ok=True)
    new = not results.exists()
    with results.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_id", "dataset", "fusion_mode", "split", "query_set", "metric", "value"])
        for name, val in metrics.items():
            w.writerow([args.run_id, args.dataset, fusion_mode, args.split, "all", name, f"{val:.6f}"])

    print(
        f"Evaluated {len(ground_truth)} queries | avg={avg_ms:.2f} ms/query | "
        f"peak_ram={report.peak_ram_mb:.1f} MB | peak_vram={report.peak_vram_mb:.1f} MB | "
        f"params={report.parameter_counts['total']:,}"
    )
    for name, val in metrics.items():
        print(f"  {name}: {val:.4f}")


if __name__ == "__main__":
    main()
