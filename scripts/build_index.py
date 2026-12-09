"""Offline indexing script: encode corpus images and persist NumpyIndex."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, UnidentifiedImageError

from cir.data import load_cirr_corpus, load_pinpoint_corpus
from cir.index import NumpyIndex
from cir.pipeline import build_encoder_from_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline image vector index.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--dataset", choices=("cirr", "pinpoint"), default="cirr")
    parser.add_argument("--split", default="val", help="CIRR split (train/val/test1)")
    parser.add_argument("--output", default=None, help="Override index output dir")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Optional max images (0 = all)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset == "cirr":
        catalog = load_cirr_corpus(cfg["data"]["cirr_root"], split=args.split)
    else:
        catalog = load_pinpoint_corpus(cfg["data"]["pinpoint_root"])

    image_ids = catalog.image_ids
    if args.limit > 0:
        image_ids = image_ids[: args.limit]

    encoder = build_encoder_from_config(cfg).load()
    t0 = perf_counter()
    kept_ids: list[str] = []
    vec_chunks: list[np.ndarray] = []
    norm_chunks: list[np.ndarray] = []
    skipped = 0
    total = len(image_ids)

    batch_imgs: list[Image.Image] = []
    batch_ids: list[str] = []

    def _flush() -> None:
        if not batch_imgs:
            return
        enc = encoder.encode_images(batch_imgs)
        vec_chunks.append(enc.vecs)
        if hasattr(enc, "raw_norms"):
            norm_chunks.append(enc.raw_norms)
        kept_ids.extend(batch_ids)
        for im in batch_imgs:
            im.close()
        batch_imgs.clear()
        batch_ids.clear()

    for idx, img_id in enumerate(image_ids, start=1):
        try:
            img = Image.open(catalog.get_path(img_id)).convert("RGB")
            batch_imgs.append(img)
            batch_ids.append(img_id)
        except (FileNotFoundError, UnidentifiedImageError, OSError):
            skipped += 1
        if len(batch_imgs) >= args.batch_size:
            _flush()
        if idx % 2000 == 0 or idx == total:
            _flush()
            elapsed = perf_counter() - t0
            print(f"[{idx}/{total}] indexed={len(kept_ids)}, skipped={skipped}, elapsed={elapsed:.1f}s")

    _flush()
    mat = np.concatenate(vec_chunks, axis=0) if vec_chunks else np.empty((0, encoder.dim), dtype=np.float32)
    raw_norms = np.concatenate(norm_chunks, axis=0) if norm_chunks else None
    index = NumpyIndex(mat=mat, image_ids=kept_ids, raw_norms=raw_norms)
    out_dir = Path(args.output or cfg["data"]["index_dir"])
    index.save(out_dir)
    elapsed = perf_counter() - t0
    print(f"Indexed {len(kept_ids)} images -> {out_dir} in {elapsed:.2f}s (skipped={skipped})")


if __name__ == "__main__":
    main()
