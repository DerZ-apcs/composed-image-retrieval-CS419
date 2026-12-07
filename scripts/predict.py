"""Generate Codabench submission file for CIRR test1 or PinPoint."""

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
from cir.pipeline import CIRPipeline, build_encoder_from_config, load_config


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
    out = export_submission(predictions, args.output, top_k=top_k)
    print(f"Exported {len(predictions)} queries -> {out} (avg {avg_ms:.2f} ms/query)")


if __name__ == "__main__":
    main()
