"""Evaluate CIR pipeline on CIRR (mAP@K, Recall@K for K={1,5,10,25,50})."""

from __future__ import annotations

import argparse

from cir.data import load_cirr_corpus, load_cirr_queries
from cir.eval import evaluate_predictions
from cir.index import NumpyIndex
from cir.pipeline import CIRPipeline, build_encoder_from_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CIR pipeline on CIRR.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--index-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cirr_root = cfg["data"]["cirr_root"]
    catalog = load_cirr_corpus(cirr_root, split=args.split)
    queries = load_cirr_queries(cirr_root, split=args.split)
    index = NumpyIndex.load(args.index_dir or cfg["data"]["index_dir"])

    encoder = build_encoder_from_config(cfg).load()
    fusion_cfg = cfg.get("fusion", {})
    top_k = int(cfg.get("retrieval", {}).get("top_k", 50))
    pipeline = CIRPipeline(
        encoder=encoder,
        index=index,
        fusion_method=fusion_cfg.get("method", "slerp"),
        alpha=float(fusion_cfg.get("alpha", 0.5)),
    )

    predictions, avg_ms = pipeline.retrieve_batch(queries, catalog=catalog, top_k=top_k)
    ground_truth = {q.query_id: q.target_ids for q in queries if q.target_ids}
    metrics = evaluate_predictions(predictions, ground_truth)

    print(f"Evaluated {len(ground_truth)} queries (avg latency: {avg_ms:.2f} ms/query)")
    for name, val in metrics.items():
        print(f"  {name}: {val:.4f}")


if __name__ == "__main__":
    main()
