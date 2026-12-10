"""Phase B: export the team output files (Quy tac 2) for a GME-Qwen2-VL model (e.g. merged P1+P2).

Multi-image queries pass every reference image to the MLLM (early fusion), as P1/P2 do.

Example (Colab L4):
    python scripts/export_gme_outputs.py --model $CKPT/gme_merged_p1_p2 \
        --cirr-root data/cirr --out-dir $OUT/gme_merged_p1_p2 --splits cirr_val cirr_test1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from cir.data import CIRQuery, ImageCatalog, load_cirr_corpus, load_cirr_layout, load_cirr_queries
from cir.encoders import GMEQwen2VLEncoder
from cir.eval import SystemProfiler, count_parameters
from cir.eval.outputs import save_cirr_split, save_pinpoint
from cir.fusion.score_fusion import cirr_metrics, mask_columns

VISION = "<|vision_start|><|image_pad|><|vision_end|>"
SPLIT_OUT_NAME = {"val": "cirr_dev", "test1": "cirr_test1"}


def encode_gallery(enc: GMEQwen2VLEncoder, catalog: ImageCatalog, ids: list[str], bs: int) -> np.ndarray:
    out = []
    for s in range(0, len(ids), bs):
        imgs = [Image.open(catalog.get_path(i)).convert("RGB") for i in ids[s:s + bs]]
        out.append(enc.encode_images(imgs).vecs)
        if (s // bs) % 50 == 0:
            print(f"    gallery {s + len(imgs)}/{len(ids)}", flush=True)
    return np.concatenate(out)


def encode_queries(enc: GMEQwen2VLEncoder, catalog: ImageCatalog, queries: list[CIRQuery], bs: int) -> np.ndarray:
    out = []
    for s in range(0, len(queries), bs):
        prompts, flat = [], []
        for q in queries[s:s + bs]:
            refs = [r for r in q.reference_ids if r in catalog.id_to_path]
            flat += [Image.open(catalog.get_path(r)).convert("RGB") for r in refs]
            prompts.append(enc._format_prompt(enc.cir_instruction, VISION * len(refs) + q.modification_text))
        out.append(enc._embed_batch(prompts, flat_images=flat or None))
        if (s // bs) % 50 == 0:
            print(f"    queries {s + len(prompts)}/{len(queries)}", flush=True)
    return np.concatenate(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Export GME outputs (sim matrices, PinPoint embeddings, metrics).")
    p.add_argument("--model", required=True, help="Merged model folder or HF id")
    p.add_argument("--lora", default=None, help="Optional single LoRA adapter (to export P1 or P2 alone)")
    p.add_argument("--cirr-root", default="data/cirr")
    p.add_argument("--pinpoint-root", default=None)
    p.add_argument("--splits", nargs="+", default=["cirr_val", "cirr_test1"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bank-size", type=int, default=2000, help="CIRR train queries for QB-Norm (0 = none)")
    p.add_argument("--max-image-tokens", type=int, default=256)
    p.add_argument("--min-image-tokens", type=int, default=64)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--profile-queries", type=int, default=100)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = GMEQwen2VLEncoder(hf_id=args.model, device=device, dtype=args.dtype,
                            min_image_tokens=args.min_image_tokens, max_image_tokens=args.max_image_tokens,
                            lora_path=args.lora).load()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    bank_vecs = None
    if args.bank_size > 0:
        tr_cat, tr_q = load_cirr_corpus(args.cirr_root, "train"), load_cirr_queries(args.cirr_root, "train")
        rng = np.random.default_rng(42)
        pick = np.sort(rng.choice(len(tr_q), size=min(args.bank_size, len(tr_q)), replace=False))
        print(f"Encoding QB-Norm bank ({len(pick)} CIRR train queries)")
        bank_vecs = encode_queries(enc, tr_cat, [tr_q[int(i)] for i in pick], args.batch_size)

    metrics: dict = {"model": args.model, "lora": args.lora}
    for split in args.splits:
        t0 = perf_counter()
        if split == "pinpoint":
            if not args.pinpoint_root:
                print("[pinpoint] --pinpoint-root missing -> skipped")
                continue
            from cir.data import load_pinpoint_corpus, load_pinpoint_queries

            cat, qs = load_pinpoint_corpus(args.pinpoint_root), load_pinpoint_queries(args.pinpoint_root)
            g = encode_gallery(enc, cat, list(cat.image_ids), args.batch_size)
            q = encode_queries(enc, cat, qs, args.batch_size)
            save_pinpoint(out, q, g, [x.query_id for x in qs], list(cat.image_ids), bank_vecs)
            print(f"[pinpoint] done in {perf_counter() - t0:.0f}s")
            continue
        s = split.replace("cirr_", "")
        cat, qs = load_cirr_corpus(args.cirr_root, s), load_cirr_queries(args.cirr_root, s)
        gids = list(cat.image_ids)
        print(f"[{split}] {len(qs)} queries, {len(gids)} gallery")
        g = encode_gallery(enc, cat, gids, args.batch_size)
        q = encode_queries(enc, cat, qs, args.batch_size)
        sims = q @ g.T
        name = SPLIT_OUT_NAME[s]
        save_cirr_split(out, name, sims, [x.query_id for x in qs], gids,
                        bank_vecs @ g.T if bank_vecs is not None else None)
        print(f"[{split}] saved sim_{name}.npy in {perf_counter() - t0:.0f}s")
        if s == "val":
            lay = load_cirr_layout(args.cirr_root, "val")
            metrics["cirr_dev"] = cirr_metrics(mask_columns(sims, lay["ref_cols"]), lay["target_cols"], lay["subset_cols"])
            print("  dev metrics:", {k: round(v, 4) for k, v in metrics["cirr_dev"].items()})
            if args.profile_queries > 0:
                gal = torch.from_numpy(g).to(device)
                with SystemProfiler(models={"gme": enc.model}) as prof:
                    for qq in qs[: args.profile_queries]:
                        v = enc.encode_composed([cat.get_path(r) for r in qq.reference_ids], qq.modification_text)
                        torch.topk(torch.from_numpy(v).to(device) @ gal.T, k=50)
                        if device == "cuda":
                            torch.cuda.synchronize()
                rep = prof.build_report(min(args.profile_queries, len(qs)), enforce_budget=False).to_dict()
                rep.update({"precision": args.dtype, "params": count_parameters(enc.model)})
                (out / "profile.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
                metrics["efficiency"] = {k: rep[k] for k in ("avg_latency_ms", "peak_vram_mb", "precision", "params")}

    (out / "metrics_dev.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
