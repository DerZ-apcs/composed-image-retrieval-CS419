"""Train a Combiner network on CIRR (using frozen backbone embeddings)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from cir.data import CIRQuery, ImageCatalog, load_cirr_corpus, load_cirr_queries
from cir.eval import evaluate_predictions
from cir.fusion import Combiner
from cir.index import NumpyIndex
from cir.pipeline import build_encoder_from_config, load_config, resolve_device


def _encode_split_embeddings(
    encoder,
    catalog: ImageCatalog,
    queries: list[CIRQuery],
    cache_dir: Path,
    split: str,
) -> tuple[NumpyIndex, np.ndarray, np.ndarray, np.ndarray, list[CIRQuery]]:
    """Encode or load cached image & text embeddings for a CIRR split."""
    split_cache = cache_dir / split
    idx_dir = split_cache / "index"
    if (idx_dir / "embeddings.npy").exists():
        index = NumpyIndex.load(idx_dir)
    else:
        vecs = []
        for img_id in catalog.image_ids:
            with Image.open(catalog.get_path(img_id)) as img:
                vecs.append(encoder.encode_image(img.convert("RGB")).vecs[0])
        mat = np.stack(vecs, axis=0)
        index = NumpyIndex(mat=mat, image_ids=catalog.image_ids)
        index.save(idx_dir)

    valid_queries = [
        q
        for q in queries
        if q.reference_ids
        and q.target_ids
        and q.reference_ids[0] in index.id_to_row
        and q.target_ids[0] in index.id_to_row
    ]

    txt_cache = split_cache / "text_vecs.npy"
    if txt_cache.exists():
        text_vecs = np.load(txt_cache)
    else:
        texts = [q.modification_text for q in valid_queries]
        chunks = [encoder.encode(texts[i : i + 64]).vecs for i in range(0, len(texts), 64)]
        text_vecs = np.concatenate(chunks, axis=0) if chunks else np.empty((0, encoder.dim), dtype=np.float32)
        split_cache.mkdir(parents=True, exist_ok=True)
        np.save(txt_cache, text_vecs)

    ref_vecs = np.stack([index.mat[index.id_to_row[q.reference_ids[0]]] for q in valid_queries], axis=0)
    tgt_vecs = np.stack([index.mat[index.id_to_row[q.target_ids[0]]] for q in valid_queries], axis=0)
    return index, ref_vecs, text_vecs, tgt_vecs, valid_queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Combiner on CIRR.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--cache-dir", default="artifacts/cirr_cache")
    parser.add_argument("--output", default="artifacts/combiner/best.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(str(cfg["encoder"].get("device", "auto")))
    encoder = build_encoder_from_config(cfg).load()

    cirr_root = cfg["data"]["cirr_root"]
    cache_dir = Path(args.cache_dir)

    train_cat = load_cirr_corpus(cirr_root, split="train")
    train_queries = load_cirr_queries(cirr_root, split="train")
    _, tr_ref, tr_txt, tr_tgt, _ = _encode_split_embeddings(
        encoder, train_cat, train_queries, cache_dir, "train"
    )

    val_cat = load_cirr_corpus(cirr_root, split="val")
    val_queries = load_cirr_queries(cirr_root, split="val")
    val_index, va_ref, va_txt, _, va_valid = _encode_split_embeddings(
        encoder, val_cat, val_queries, cache_dir, "val"
    )
    val_gt = {q.query_id: q.target_ids for q in va_valid}

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(tr_ref),
            torch.from_numpy(tr_txt),
            torch.from_numpy(tr_tgt),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )

    model = Combiner(
        embed_dim=int(cfg["encoder"]["dim"]),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_r10 = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for b_ref, b_txt, b_tgt in loader:
            b_ref, b_txt, b_tgt = b_ref.to(device), b_txt.to(device), b_tgt.to(device)
            optimizer.zero_grad()
            loss = model.contrastive_loss(b_ref, b_txt, b_tgt)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()

        # Quick validation
        model.eval()
        with torch.no_grad():
            composed = model(
                torch.from_numpy(va_ref).to(device),
                torch.from_numpy(va_txt).to(device),
            ).cpu().numpy()

        preds: dict[str, list[str]] = {}
        for q, qvec in zip(va_valid, composed):
            ids, _ = val_index.search_ids(qvec, k=50, exclude_ids=q.reference_ids)
            preds[q.query_id] = ids

        metrics = evaluate_predictions(preds, val_gt, ks=(1, 5, 10, 50))
        avg_loss = total_loss / max(1, len(loader))
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"R@1={metrics['Recall@1']:.4f} R@5={metrics['Recall@5']:.4f} "
            f"R@10={metrics['Recall@10']:.4f} R@50={metrics['Recall@50']:.4f}"
        )
        if metrics["Recall@10"] > best_r10:
            best_r10 = metrics["Recall@10"]
            model.save(args.output)
            print(f"  -> Saved new best checkpoint ({best_r10:.4f}) to {args.output}")


if __name__ == "__main__":
    main()
