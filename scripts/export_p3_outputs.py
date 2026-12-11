"""Export P3 (fine-tuned BGE-VL-large) outputs in the CIR_Project format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cir.data import (
    load_cirr_corpus,
    load_cirr_queries,
    load_pinpoint_corpus,
    load_pinpoint_queries,
)
from cir.eval import SystemProfiler, evaluate_predictions
from cir.pipeline import build_pipeline_from_config, load_config
from predict_codabench import build_catalog_index  # sits next to this file in scripts/


def dump(obj, path) -> None:
    Path(path).write_text(json.dumps(obj), encoding="utf-8")


def top50_metrics(sim: np.ndarray, queries, gallery_ids: list[str], k: int = 50) -> dict:
    """Metrics only: reference images are masked on a COPY, the saved matrix stays raw."""
    col = {g: i for i, g in enumerate(gallery_ids)}
    preds = {}
    for qi, q in enumerate(queries):
        row = sim[qi].copy()
        for r in q.reference_ids:
            if r in col:
                row[col[r]] = -np.inf
        cand = np.argpartition(-row, k - 1)[:k]
        cand = cand[np.lexsort((cand, -row[cand]))]
        preds[q.query_id] = [gallery_ids[int(c)] for c in cand]
    gt = {q.query_id: q.target_ids for q in queries if q.target_ids}
    m = evaluate_predictions(preds, gt)
    ks = (1, 5, 10, 25, 50)
    m["overall_approx"] = (
        0.7 * sum(m[f"mAP@{x}"] for x in ks) / len(ks)
        + 0.3 * sum(m[f"Recall@{x}"] for x in ks) / len(ks)
    )
    return {name: float(v) for name, v in m.items()}


def encode_part(cfg, catalog, queries, work_dir: Path, batch_size: int):
    index = build_catalog_index(cfg, catalog, work_dir, batch_size=batch_size)
    pipe = build_pipeline_from_config(cfg, index, load_models=True)
    t0 = perf_counter()
    q = np.stack([pipe.compose_query(x, catalog=catalog) for x in queries]).astype(np.float32)
    print(f"  gallery={len(index.image_ids)} queries={len(queries)} composed in {perf_counter() - t0:.1f}s")
    return pipe, index, q


def main() -> None:
    ap = argparse.ArgumentParser(description="Export P3 outputs.")
    ap.add_argument("--config", default="configs/bge_vl_p3.yaml")
    ap.add_argument("--out-dir", required=True, help="one dir PER checkpoint (indexes are cached inside)")
    ap.add_argument("--parts", default="dev,test1,pinpoint")
    ap.add_argument("--pinpoint-queries-file", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--profile-queries", type=int, default=500)
    ap.add_argument("--keep-cirr-prefix", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts = set(args.parts.split(","))
    strip = (lambda ids: list(ids)) if args.keep_cirr_prefix else (
        lambda ids: [i.removeprefix("cirr:img:") for i in ids])
    root = cfg["data"]["cirr_root"]
    eff: dict = {}

    for part, split in (("dev", "val"), ("test1", "test1")):
        if part not in parts:
            continue
        print(f"[{part}] CIRR split={split}")
        catalog = load_cirr_corpus(root, split=split)
        queries = load_cirr_queries(root, split=split)
        pipe, index, q = encode_part(cfg, catalog, queries, out / "_index" / part, args.batch_size)

        sim = (q @ index.mat.astype(np.float32).T).astype(np.float32)   # raw cosine, FULL gallery
        np.save(out / f"sim_cirr_{part}.npy", sim)
        dump(strip(index.image_ids), out / f"cirr_{part}_ids.json")
        dump([x.query_id for x in queries], out / f"cirr_{part}_query_ids.json")
        print("  sim", sim.shape, sim.dtype)

        if part == "dev":
            m = top50_metrics(sim, queries, index.image_ids)
            dump(m, out / "metrics_dev.json")
            print("  " + " ".join(f"{k}={v:.4f}" for k, v in m.items() if "@" in k or k == "overall_approx"))

            n = min(args.profile_queries, len(queries))
            pipe.retrieve_batch(queries[:5], catalog=catalog, top_k=50)   # warm-up
            with SystemProfiler(models=pipe.get_models_dict()) as prof:
                _, avg_ms = pipe.retrieve_batch(queries[:n], catalog=catalog, top_k=50)
            rep = prof.build_report(num_queries=n, enforce_budget=False)
            rep.save(out / "profile_p3.json")
            eff.update(avg_ms_per_query=avg_ms, peak_vram_mb=rep.peak_vram_mb,
                       peak_ram_mb=rep.peak_ram_mb, params=rep.parameter_counts["total"])

    if "pinpoint" in parts:
        print("[pinpoint]")
        pr = cfg["data"]["pinpoint_root"]
        catalog = load_pinpoint_corpus(pr)
        queries = load_pinpoint_queries(pr, queries_file=args.pinpoint_queries_file)
        _, index, q = encode_part(cfg, catalog, queries, out / "_index" / "pinpoint", args.batch_size)
        np.save(out / "query_embs_pinpoint.npy", q.astype(np.float16))
        np.save(out / "gallery_embs_pinpoint.npy", index.mat.astype(np.float16))
        dump([x.query_id for x in queries], out / "query_ids.json")
        dump(list(index.image_ids), out / "gallery_ids.json")

    ck = Path(str(cfg["encoder"]["hf_id"]))
    eff["precision"] = str(cfg["encoder"].get("dtype"))
    eff["checkpoint_size_mb"] = (
        round(sum(f.stat().st_size for f in ck.rglob("*") if f.is_file()) / 2**20, 1)
        if ck.is_dir() else None)
    dump(eff, out / "efficiency_p3.json")
    print("done ->", out, eff)


if __name__ == "__main__":
    main()