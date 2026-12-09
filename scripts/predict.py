"""Generate Codabench submission file for CIRR test1 or PinPoint (single or ensemble)."""

from __future__ import annotations

import argparse

from cir.data import (
    load_cirr_corpus,
    load_cirr_queries,
    load_pinpoint_corpus,
    load_pinpoint_queries,
)
from cir.eval import export_submission
from cir.index import NumpyIndex
from cir.pipeline import build_pipeline_from_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Codabench CIR submission.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--dataset", choices=("cirr", "pinpoint"), default="cirr")
    parser.add_argument("--split", default="test1", help="CIRR split (e.g. test1)")
    parser.add_argument("--queries-file", default=None, help="Optional PinPoint queries path")
    parser.add_argument("--index-dir", default=None)
    parser.add_argument("--output", default="artifacts/submission.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset == "cirr":
        catalog = load_cirr_corpus(cfg["data"]["cirr_root"], split=args.split)
        queries = load_cirr_queries(cfg["data"]["cirr_root"], split=args.split)
    else:
        catalog = load_pinpoint_corpus(cfg["data"]["pinpoint_root"])
        queries = load_pinpoint_queries(
            cfg["data"]["pinpoint_root"], queries_file=args.queries_file
        )

    index = None
    if "ensemble" not in cfg:
        hub_w = float(cfg.get("retrieval", {}).get("hubness_weight", 0.0))
        index = NumpyIndex.load(args.index_dir or cfg["data"]["index_dir"], hubness_weight=hub_w)

    pipeline = build_pipeline_from_config(cfg, index, load_models=True)
    top_k = int(cfg.get("retrieval", {}).get("top_k", 50))

    predictions, avg_ms = pipeline.retrieve_batch(queries, catalog=catalog, top_k=top_k)
    out = export_submission(predictions, args.output, top_k=top_k)
    print(f"Exported {len(predictions)} queries -> {out} (avg {avg_ms:.2f} ms/query)")


if __name__ == "__main__":
    main()
