"""Offline indexing script: encode corpus images and persist NumpyIndex."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from cir.data import load_cirr_corpus, load_pinpoint_corpus
from cir.index import NumpyIndex
from cir.pipeline import build_encoder_from_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline image vector index.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--dataset", choices=("cirr", "pinpoint"), default="cirr")
    parser.add_argument("--split", default="val", help="CIRR split (train/val/test1)")
    parser.add_argument("--output", default=None, help="Override index output dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset == "cirr":
        catalog = load_cirr_corpus(cfg["data"]["cirr_root"], split=args.split)
    else:
        catalog = load_pinpoint_corpus(cfg["data"]["pinpoint_root"])

    encoder = build_encoder_from_config(cfg).load()
    t0 = perf_counter()
    vecs: list[np.ndarray] = []
    for img_id in catalog.image_ids:
        with Image.open(catalog.get_path(img_id)) as img:
            enc = encoder.encode_image(img.convert("RGB"))
        vecs.append(enc.vecs[0])

    mat = np.stack(vecs, axis=0) if vecs else np.empty((0, encoder.dim), dtype=np.float32)
    index = NumpyIndex(mat=mat, image_ids=catalog.image_ids)
    out_dir = Path(args.output or cfg["data"]["index_dir"])
    index.save(out_dir)
    elapsed = perf_counter() - t0
    print(f"Indexed {len(catalog)} images -> {out_dir} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
