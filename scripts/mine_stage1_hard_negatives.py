"""Mine Stage-1 Hard Negatives (Top-1..20 mistakes + img_set) on CIRR train for Reranker training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cir.data import load_cirr_corpus, load_cirr_queries
from cir.index import NumpyIndex
from cir.pipeline import CIRPipeline, build_pipeline_from_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Stage-1 Hard Negatives on CIRR train.")
    parser.add_argument("--cirr-root", default="data/cirr")
    parser.add_argument("--bge-config", default="configs/bge_vl.yaml")
    parser.add_argument("--bge-train-index", default="artifacts/bge_vl_cache/train/index")
    parser.add_argument("--siglip-config", default="configs/combiner_hn.yaml")
    parser.add_argument("--siglip-train-index", default="artifacts/cirr_cache/train/index")
    parser.add_argument("--p1-train-sim", default=None, help="Optional [N_q, N_gal] P1 train sim .npy")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-neg-per-query", type=int, default=7)
    parser.add_argument("--output", default="artifacts/reranker_train_triplets.jsonl")
    args = parser.parse_args()

    catalog = load_cirr_corpus(args.cirr_root, split="train")
    queries = load_cirr_queries(args.cirr_root, split="train")
    valid_qs = [q for q in queries if q.reference_ids and q.target_ids]

    bge_idx = NumpyIndex.load(args.bge_train_index)
    sig_idx = NumpyIndex.load(args.siglip_train_index)
    assert bge_idx.image_ids == sig_idx.image_ids == catalog.image_ids

    bge_pipe = build_pipeline_from_config(load_config(args.bge_config), bge_idx, load_models=True)
    sig_pipe = build_pipeline_from_config(load_config(args.siglip_config), sig_idx, load_models=True)
    assert isinstance(bge_pipe, CIRPipeline) and isinstance(sig_pipe, CIRPipeline)

    p1_sim = np.load(args.p1_train_sim, mmap_mode="r") if args.p1_train_sim else None
    gallery_ids = catalog.image_ids
    id_to_col = {gid: i for i, gid in enumerate(gallery_ids)}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with out_path.open("w", encoding="utf-8") as fout:
        for qi, q in enumerate(valid_qs):
            qb = bge_pipe.compose_query(q, catalog=catalog)
            qs = sig_pipe.compose_query(q, catalog=catalog)
            sb = bge_idx.score_all(qb)
            ss = sig_idx.score_all(qs)
            sb = (sb - sb.mean()) / max(float(sb.std()), 1e-8)
            ss = (ss - ss.mean()) / max(float(ss.std()), 1e-8)
            score = 0.7 * sb + 0.4 * ss

            if p1_sim is not None:
                sp = np.asarray(p1_sim[qi], dtype=np.float32)
                valid = sp >= -1e8
                m = sp[valid].mean()
                sd = max(float(sp[valid].std()), 1e-8)
                sp_z = np.where(valid, (sp - m) / sd, 0.0)
                score = score + sp_z

            for rid in q.reference_ids:
                col = id_to_col.get(rid)
                if col is not None:
                    score[col] = -np.inf

            cand = np.argpartition(-score, args.top_k - 1)[: args.top_k]
            order = np.lexsort((cand, -score[cand]))
            top_ids = [gallery_ids[int(c)] for c in cand[order]]

            tgt = q.target_ids[0]
            excluded = set(q.reference_ids) | {tgt}
            # Prioritize Stage-1 mistakes at top ranks, then fill from img_set hard negatives
            negs: list[str] = []
            for iid in top_ids:
                if iid not in excluded and iid not in negs:
                    negs.append(iid)
                    if len(negs) >= args.max_neg_per_query:
                        break
            for iid in q.group_ids:
                if len(negs) >= args.max_neg_per_query:
                    break
                if iid not in excluded and iid not in negs:
                    negs.append(iid)

            if negs:
                rec = {
                    "query_id": q.query_id,
                    "reference_ids": q.reference_ids,
                    "modification_text": q.modification_text,
                    "positive_id": tgt,
                    "hard_negative_ids": negs,
                    "group_ids": q.group_ids,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1

            if (qi + 1) % 5000 == 0 or qi + 1 == len(valid_qs):
                print(f"  Mined [{qi + 1}/{len(valid_qs)}] -> {written} records")

    print(f"Saved {written} hard-negative training records -> {out_path}")


if __name__ == "__main__":
    main()
