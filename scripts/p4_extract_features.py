"""P4 step 1: encode images + modification texts of each split with the frozen SigLIP2 encoder.

Resumable: images are written in shards of ``--shard-size``; if Colab disconnects,
re-running the same command skips finished shards. Point ``--cache-dir`` at Drive
so the work survives the runtime.

Example (Colab):
    python scripts/p4_extract_features.py --config configs/p4_siglip2_so400m.yaml \
        --cache-dir /content/drive/MyDrive/CIR_Project/checkpoints/p4_siglip2_combiner/features \
        --splits cirr_train cirr_val cirr_test1 magicbrush ip2p
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from cir.data import load_split
from cir.features import is_complete, split_dir
from cir.pipeline import build_encoder_from_config, load_config


class _ImageDataset(Dataset):
    def __init__(self, paths: list[Path], preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        try:
            with Image.open(self.paths[i]) as im:
                return self.preprocess(im.convert("RGB")), True
        except Exception:  # missing / corrupt file -> zero vector, reported in meta.json
            return None, False


def _collate(batch):
    ok = [b[1] for b in batch]
    tensors = [b[0] for b in batch if b[1]]
    return (torch.stack(tensors) if tensors else None), ok


def _encode_images(encoder, paths: list[Path], shard_dir: Path, shard_size: int,
                   batch_size: int, workers: int) -> tuple[np.ndarray, int]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(paths) + shard_size - 1) // shard_size
    missing = 0
    for s in range(n_shards):
        shard_file = shard_dir / f"{s:05d}.npy"
        if shard_file.exists():
            continue
        chunk = paths[s * shard_size:(s + 1) * shard_size]
        loader = DataLoader(_ImageDataset(chunk, encoder.preprocess), batch_size=batch_size,
                            num_workers=workers, collate_fn=_collate, pin_memory=True)
        out = np.zeros((len(chunk), encoder.dim), dtype=np.float16)
        pos = 0
        t0 = perf_counter()
        for pixels, ok in loader:
            if pixels is not None:
                with torch.inference_mode():
                    pixels = pixels.to(encoder.device, dtype=getattr(torch, encoder.dtype))
                    feats = encoder.model.encode_image(pixels).float()
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                feats = feats.cpu().numpy()
                fi = 0
                for j, good in enumerate(ok):
                    if good:
                        out[pos + j] = feats[fi]
                        fi += 1
            missing += sum(1 for g in ok if not g)
            pos += len(ok)
        tmp = shard_file.with_suffix(".tmp.npy")
        np.save(tmp, out)
        os.replace(tmp, shard_file)
        print(f"    shard {s + 1}/{n_shards} ({len(chunk)} imgs, {perf_counter() - t0:.0f}s)", flush=True)
    mats = [np.load(shard_dir / f"{s:05d}.npy") for s in range(n_shards)]
    mat = np.concatenate(mats, axis=0) if mats else np.zeros((0, encoder.dim), np.float16)
    # Missing images are all-zero rows; count them again so resumed runs report them too.
    missing = int((np.abs(mat).sum(axis=1) == 0).sum())
    return mat, missing


def _encode_texts(encoder, texts: list[str], batch_size: int = 256) -> np.ndarray:
    out = np.zeros((len(texts), encoder.dim), dtype=np.float16)
    for s in range(0, len(texts), batch_size):
        out[s:s + batch_size] = encoder.encode(texts[s:s + batch_size]).vecs.astype(np.float16)
    return out


def extract_split(cfg: dict, encoder, split: str, cache_dir: Path, shard_size: int,
                  batch_size: int, workers: int, force: bool = False) -> None:
    d = split_dir(cache_dir, split)
    if is_complete(cache_dir, split) and not force:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta.get("hf_id") != encoder.hf_id:
            raise RuntimeError(f"{d} was built with {meta.get('hf_id')}, not {encoder.hf_id}; use another --cache-dir")
        print(f"[{split}] already complete -> skip")
        return
    if force and d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)

    catalog, queries = load_split(cfg, split)
    img_ids = list(catalog.image_ids)
    print(f"[{split}] {len(img_ids)} images, {len(queries)} queries", flush=True)

    mat, missing = _encode_images(encoder, [catalog.get_path(i) for i in img_ids],
                                  d / "img_shards", shard_size, batch_size, workers)
    if missing:
        print(f"  WARNING: {missing} images could not be read (stored as zero vectors)")

    txt = _encode_texts(encoder, [q.modification_text for q in queries])
    qjson = [
        {"id": q.query_id, "refs": list(q.reference_ids), "text": q.modification_text,
         "targets": list(q.target_ids), "group": list(q.group_ids)}
        for q in queries
    ]
    np.save(d / "txt_embs.npy", txt)
    (d / "queries.json").write_text(json.dumps(qjson), encoding="utf-8")
    (d / "img_ids.json").write_text(json.dumps(img_ids), encoding="utf-8")
    np.save(d / "img_embs.npy", mat)
    (d / "meta.json").write_text(json.dumps({
        "hf_id": encoder.hf_id, "dim": encoder.dim, "split": split,
        "num_images": len(img_ids), "num_queries": len(queries), "missing_images": missing,
    }, indent=2), encoding="utf-8")
    shutil.rmtree(d / "img_shards", ignore_errors=True)
    print(f"[{split}] done -> {d}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Extract frozen SigLIP2 features for P4 (resumable).")
    p.add_argument("--config", default="configs/p4_siglip2_so400m.yaml")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--splits", nargs="+", required=True)
    p.add_argument("--hf-id", default=None, help="Override encoder.hf_id (e.g. a small model for smoke tests)")
    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--shard-size", type=int, default=4096)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    p.add_argument("--force", action="store_true", help="Recompute even if the split is complete")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.hf_id:
        cfg["encoder"]["hf_id"] = args.hf_id
    if args.dim:
        cfg["encoder"]["dim"] = args.dim
    encoder = build_encoder_from_config(cfg).load()
    print(f"Encoder {encoder.hf_id} on {encoder.device} ({encoder.dtype}), dim={encoder.dim}")

    cache = Path(args.cache_dir)
    for split in args.splits:
        extract_split(cfg, encoder, split, cache, args.shard_size, args.batch_size, args.workers, args.force)


if __name__ == "__main__":
    main()
