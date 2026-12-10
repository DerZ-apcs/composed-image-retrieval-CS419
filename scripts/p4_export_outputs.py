"""P4 step 3: export the team output files (Quy tac 2) for SigLIP2 + Combiner, plus efficiency numbers.

Writes to ``--out-dir`` (e.g. CIR_Project/outputs/p4_siglip2_combiner/):
  sim_cirr_dev.npy, sim_cirr_test1.npy   float32 raw cosine over the full gallery (refs NOT masked)
  sim_qbank_cirr_{dev,test1}.npy         float16 TRAIN-query bank sims (for QB-Norm in the ensemble)
  query_embs_pinpoint.npy, gallery_embs_pinpoint.npy, qbank_embs_pinpoint.npy (float16, if cached)
  query_ids.json, gallery_ids.json       dicts keyed by split
  metrics_dev.json                       CIRR dev metrics (refs masked) + efficiency
  profile.json                           Peak VRAM, latency ms/query, precision, params, checkpoint size

Multi-image queries (reference_image_id_2) are mean-pooled (pool_reference_embeddings).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from cir.eval import SystemProfiler, count_parameters
from cir.eval.outputs import save_cirr_split, save_pinpoint
from cir.features import SplitFeatures, is_complete, load_split_features
from cir.fusion import Combiner
from cir.fusion.score_fusion import cirr_metrics, mask_columns
from cir.pipeline import build_encoder_from_config, load_config

SPLIT_OUT_NAME = {"cirr_val": "cirr_dev", "cirr_test1": "cirr_test1"}


@torch.no_grad()
def compose(model: Combiner, feats: SplitFeatures, device: str, idx: np.ndarray | None = None) -> np.ndarray:
    ref, _ = feats.pooled_refs()
    txt = feats.txt_embs
    if idx is not None:
        ref, txt = ref[idx], txt[idx]
    out = []
    for s in range(0, len(ref), 4096):
        out.append(model(torch.from_numpy(ref[s:s + 4096]).to(device),
                         torch.from_numpy(txt[s:s + 4096]).to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, feats.img_embs.shape[1]), np.float32)


def dev_metrics(sims: np.ndarray, feats: SplitFeatures) -> dict[str, float]:
    masked = mask_columns(sims, [feats.rows(q["refs"]) for q in feats.queries])
    subset = [[c for c in feats.rows([m for m in q["group"] if m not in q["refs"]]) if c >= 0]
              for q in feats.queries]
    return cirr_metrics(masked, feats.target_rows(), subset)


def profile_end_to_end(cfg: dict, model: Combiner, val: SplitFeatures, cirr_root: Path,
                       n_queries: int, device: str, ckpt: Path) -> dict:
    """Latency per query from raw image + text to top-50 (gallery features pre-computed)."""
    from cir.data import load_cirr_corpus

    encoder = build_encoder_from_config(cfg).load()
    catalog = load_cirr_corpus(cirr_root, "val")
    gallery = torch.from_numpy(val.img_embs).to(device, dtype=getattr(torch, encoder.dtype))
    queries = val.queries[:n_queries]
    # warm-up
    encoder.encode(["warm up"])
    with SystemProfiler(models={"siglip2_encoder": encoder.model, "combiner": model}) as prof:
        for q in queries:
            imgs = [Image.open(catalog.get_path(r)).convert("RGB") for r in q["refs"]]
            iv = encoder.encode_images(imgs).vecs
            ref = iv.mean(axis=0)
            ref = ref / max(float(np.linalg.norm(ref)), 1e-12)
            tv = encoder.encode([q["text"]]).vecs
            with torch.no_grad():
                qv = model(torch.from_numpy(ref[None]).to(device), torch.from_numpy(tv).to(device))
                scores = qv.to(gallery.dtype) @ gallery.T
                torch.topk(scores, k=min(50, scores.shape[1]), dim=1)
            if device == "cuda":
                torch.cuda.synchronize()
    rep = prof.build_report(len(queries), enforce_budget=False).to_dict()
    enc_params = count_parameters(encoder.model)
    comb_params = count_parameters(model)
    rep.update({
        "precision": encoder.dtype,
        "encoder": encoder.hf_id,
        "params_encoder": enc_params,
        "params_combiner": comb_params,
        "params_total_p4": enc_params + comb_params,
        "checkpoint_size_mb": {
            "combiner_pt": round(ckpt.stat().st_size / 2**20, 2),
            "encoder_fp16_estimate": round(enc_params * 2 / 2**20, 1),
        },
        "latency_note": "per query: load ref image(s) + SigLIP2 image & text encode + Combiner + top-50 over cached gallery",
    })
    return rep


def main() -> None:
    p = argparse.ArgumentParser(description="Export P4 outputs (Quy tac 2) + profile (Quy tac 4).")
    p.add_argument("--config", default="configs/p4_siglip2_so400m.yaml")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--checkpoint", required=True, help="best.pt from p4_train_combiner.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["cirr_val", "cirr_test1", "pinpoint"])
    p.add_argument("--bank-split", default="cirr_train")
    p.add_argument("--bank-size", type=int, default=None)
    p.add_argument("--profile-queries", type=int, default=200, help="0 disables the end-to-end profile")
    p.add_argument("--hf-id", default=None, help="Override encoder.hf_id (smoke tests)")
    p.add_argument("--dim", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.hf_id:
        cfg["encoder"]["hf_id"] = args.hf_id
    if args.dim:
        cfg["encoder"]["dim"] = args.dim
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Combiner.load(args.checkpoint, device=device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    bank_size = args.bank_size or int(cfg.get("qbnorm", {}).get("bank_size", 5000))
    bank_q = None
    if is_complete(args.cache_dir, args.bank_split):
        bank_feats = load_split_features(args.cache_dir, args.bank_split)
        rng = np.random.default_rng(42)
        n = len(bank_feats.queries)
        idx = np.sort(rng.choice(n, size=min(bank_size, n), replace=False))
        bank_q = compose(model, bank_feats, device, idx)
        print(f"QB-Norm bank: {len(bank_q)} composed {args.bank_split} queries")
    else:
        print(f"WARNING: no cached {args.bank_split}; QB-Norm bank files will not be written")

    metrics: dict = {"model": "p4_siglip2_combiner", "checkpoint": str(args.checkpoint)}
    val_feats = None
    for split in args.splits:
        if not is_complete(args.cache_dir, split):
            print(f"[{split}] no complete feature cache -> skipped")
            continue
        f = load_split_features(args.cache_dir, split)
        t0 = perf_counter()
        q = compose(model, f, device)
        if split == "pinpoint":
            save_pinpoint(out, q, f.img_embs, [x["id"] for x in f.queries], f.img_ids, bank_q)
            print(f"[pinpoint] {q.shape[0]} queries, {f.img_embs.shape[0]} gallery -> embeddings saved")
            continue
        sims = q @ f.img_embs.T
        bank_sims = bank_q @ f.img_embs.T if bank_q is not None else None
        name = SPLIT_OUT_NAME.get(split, split)
        save_cirr_split(out, name, sims, [x["id"] for x in f.queries], f.img_ids, bank_sims)
        print(f"[{split}] sim {sims.shape} -> sim_{name}.npy ({perf_counter() - t0:.1f}s)")
        if split == "cirr_val":
            val_feats = f
            metrics["cirr_dev"] = dev_metrics(sims, f)
            print("  dev metrics:", {k: round(v, 4) for k, v in metrics["cirr_dev"].items()})

    if args.profile_queries > 0 and val_feats is not None:
        prof = profile_end_to_end(cfg, model, val_feats, Path(cfg["data"]["cirr_root"]),
                                  args.profile_queries, device, Path(args.checkpoint))
        (out / "profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
        metrics["efficiency"] = {k: prof[k] for k in ("avg_latency_ms", "peak_vram_mb", "precision",
                                                      "params_total_p4", "checkpoint_size_mb")}
        print("Profile:", json.dumps(metrics["efficiency"]))

    (out / "metrics_dev.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
