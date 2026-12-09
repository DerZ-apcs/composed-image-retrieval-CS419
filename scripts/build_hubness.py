"""Build and attach Train-QueryBank hubness_prior.npy to any offline NumpyIndex."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cir.data import load_cirr_corpus, load_cirr_queries
from cir.index import NumpyIndex, apply_inverted_softmax, compute_csls_hubness
from cir.pipeline import CIRPipeline, build_pipeline_from_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute offline Train-QueryBank hubness prior.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--target-index-dir", required=True, help="Gallery index to attach hubness_prior.npy to")
    parser.add_argument("--train-index-dir", default=None, help="Optional cached train index for fast query composition")
    parser.add_argument("--method", choices=("csls", "qbnorm"), default="qbnorm")
    parser.add_argument("--knn", type=int, default=10, help="KNN for CSLS")
    parser.add_argument("--temperature", type=float, default=20.0, help="Temperature tau for QB-Norm")
    parser.add_argument("--max-bank", type=int, default=10000, help="Max train queries in QueryBank")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cirr_root = cfg["data"]["cirr_root"]
    train_cat = load_cirr_corpus(cirr_root, split="train")
    train_queries = load_cirr_queries(cirr_root, split="train")
    if args.max_bank > 0 and len(train_queries) > args.max_bank:
        rng = np.random.default_rng(42)
        chosen = rng.choice(len(train_queries), size=args.max_bank, replace=False)
        train_queries = [train_queries[int(i)] for i in chosen]

    train_idx = NumpyIndex.load(args.train_index_dir) if args.train_index_dir else NumpyIndex.load(args.target_index_dir)
    pipe = build_pipeline_from_config(cfg, train_idx, load_models=True)
    assert isinstance(pipe, CIRPipeline)

    q_vecs = np.stack([pipe.compose_query(q, catalog=train_cat) for q in train_queries], axis=0)
    target_idx = NumpyIndex.load(args.target_index_dir)
    if args.method == "csls":
        prior = compute_csls_hubness(q_vecs, target_idx.mat, knn=args.knn)
    else:
        prior = apply_inverted_softmax(q_vecs, target_idx.mat, temperature=args.temperature)

    np.save(Path(args.target_index_dir) / "hubness_prior.npy", prior)
    print(f"Saved {args.method} hubness_prior.npy ({prior.shape}) -> {args.target_index_dir}")


if __name__ == "__main__":
    main()
