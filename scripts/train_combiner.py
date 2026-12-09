"""Train a Combiner network on CIRR with explicit img_set hard negative mining & QueryBank."""

from __future__ import annotations

import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from cir.data import CIRQuery, ImageCatalog, load_cirr_corpus, load_cirr_queries
from cir.eval import evaluate_predictions
from cir.fusion import Combiner
from cir.index import NumpyIndex, compute_csls_hubness
from cir.pipeline import build_encoder_from_config, load_config, resolve_device

MAX_HARD_NEGS = 6


def _encode_split_embeddings(
    encoder,
    catalog: ImageCatalog,
    queries: list[CIRQuery],
    cache_dir: Path,
    split: str,
    batch_size: int = 32,
) -> tuple[NumpyIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[CIRQuery]]:
    """Encode or load cached image, text, and img_set hard-negative embeddings for a CIRR split."""
    split_cache = cache_dir / split
    idx_dir = split_cache / "index"
    if (idx_dir / "embeddings.npy").exists():
        index = NumpyIndex.load(idx_dir)
    else:
        vec_chunks: list[np.ndarray] = []
        norm_chunks: list[np.ndarray] = []
        imgs: list[Image.Image] = []
        for img_id in catalog.image_ids:
            imgs.append(Image.open(catalog.get_path(img_id)).convert("RGB"))
            if len(imgs) >= batch_size:
                enc = encoder.encode_images(imgs)
                vec_chunks.append(enc.vecs)
                if hasattr(enc, "raw_norms"):
                    norm_chunks.append(enc.raw_norms)
                for im in imgs:
                    im.close()
                imgs.clear()
        if imgs:
            enc = encoder.encode_images(imgs)
            vec_chunks.append(enc.vecs)
            if hasattr(enc, "raw_norms"):
                norm_chunks.append(enc.raw_norms)
            for im in imgs:
                im.close()
            imgs.clear()
        mat = np.concatenate(vec_chunks, axis=0)
        raw_norms = np.concatenate(norm_chunks, axis=0) if norm_chunks else None
        index = NumpyIndex(mat=mat, image_ids=catalog.image_ids, raw_norms=raw_norms)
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
        text_vecs = (
            np.concatenate(chunks, axis=0)
            if chunks
            else np.empty((0, encoder.dim), dtype=np.float32)
        )
        split_cache.mkdir(parents=True, exist_ok=True)
        np.save(txt_cache, text_vecs)

    ref_vecs = np.stack(
        [index.mat[index.id_to_row[q.reference_ids[0]]] for q in valid_queries], axis=0
    )
    tgt_vecs = np.stack(
        [index.mat[index.id_to_row[q.target_ids[0]]] for q in valid_queries], axis=0
    )

    # Extract explicit hard negatives from CIRR img_set["members"] (excluding ref & target)
    n_q = len(valid_queries)
    dim = index.dim
    hn_vecs = np.zeros((n_q, MAX_HARD_NEGS, dim), dtype=np.float32)
    hn_mask = np.zeros((n_q, MAX_HARD_NEGS), dtype=bool)
    for qi, q in enumerate(valid_queries):
        excluded = set(q.reference_ids) | set(q.target_ids)
        negs = [
            m for m in q.group_ids if m not in excluded and m in index.id_to_row
        ][:MAX_HARD_NEGS]
        for ni, nid in enumerate(negs):
            hn_vecs[qi, ni] = index.mat[index.id_to_row[nid]]
            hn_mask[qi, ni] = True

    return index, ref_vecs, text_vecs, tgt_vecs, hn_vecs, hn_mask, valid_queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Combiner on CIRR with Hard Negatives.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--hard-neg-margin", type=float, default=0.05)
    parser.add_argument("--symmetric-weight", type=float, default=0.2)
    parser.add_argument("--cache-dir", default="artifacts/cirr_cache")
    parser.add_argument("--output", default="artifacts/combiner/best.pt")
    parser.add_argument("--query-bank-out", default=None, help="Optional path to save train QueryBank")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = load_config(args.config)
    device = resolve_device(str(cfg["encoder"].get("device", "auto")))
    encoder = build_encoder_from_config(cfg).load()

    cirr_root = cfg["data"]["cirr_root"]
    cache_dir = Path(args.cache_dir)

    train_cat = load_cirr_corpus(cirr_root, split="train")
    train_queries = load_cirr_queries(cirr_root, split="train")
    _, tr_ref, tr_txt, tr_tgt, tr_hn, tr_hn_mask, _ = _encode_split_embeddings(
        encoder, train_cat, train_queries, cache_dir, "train"
    )
    print(f"Train queries: {len(tr_ref)}, avg img_set hard negatives/query: {tr_hn_mask.sum(axis=1).mean():.2f}")

    val_cat = load_cirr_corpus(cirr_root, split="val")
    val_queries = load_cirr_queries(cirr_root, split="val")
    val_index, va_ref, va_txt, _, _, _, va_valid = _encode_split_embeddings(
        encoder, val_cat, val_queries, cache_dir, "val"
    )
    val_gt = {q.query_id: q.target_ids for q in va_valid}

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(tr_ref),
            torch.from_numpy(tr_txt),
            torch.from_numpy(tr_tgt),
            torch.from_numpy(tr_hn),
            torch.from_numpy(tr_hn_mask),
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

    best_r1 = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for b_ref, b_txt, b_tgt, b_hn, b_hn_m in loader:
            b_ref = b_ref.to(device)
            b_txt = b_txt.to(device)
            b_tgt = b_tgt.to(device)
            b_hn = b_hn.to(device)
            b_hn_m = b_hn_m.to(device)
            optimizer.zero_grad()
            loss = model.contrastive_loss(
                b_ref,
                b_txt,
                b_tgt,
                hard_neg_feats=b_hn,
                hard_neg_mask=b_hn_m,
                hard_neg_margin=args.hard_neg_margin,
                symmetric_weight=args.symmetric_weight,
            )
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()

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
        if metrics["Recall@1"] > best_r1:
            best_r1 = metrics["Recall@1"]
            model.save(args.output)
            print(f"  -> Saved new best checkpoint (R@1={best_r1:.4f}) to {args.output}")

    # Optionally export Train QueryBank for CSLS / QB-Norm hubness normalization
    if args.query_bank_out:
        best_model = Combiner.load(args.output, device=device)
        with torch.no_grad():
            qb_chunks = []
            for start in range(0, len(tr_ref), 1024):
                end = min(start + 1024, len(tr_ref))
                qb_chunks.append(
                    best_model(
                        torch.from_numpy(tr_ref[start:end]).to(device),
                        torch.from_numpy(tr_txt[start:end]).to(device),
                    ).cpu().numpy()
                )
            qb = np.concatenate(qb_chunks, axis=0)
        qb_path = Path(args.query_bank_out)
        qb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(qb_path, qb)
        val_index.hubness_prior = compute_csls_hubness(qb, val_index.mat, knn=10)
        val_index.save(cache_dir / "val" / "index")
        print(f"Saved Train QueryBank ({qb.shape}) -> {qb_path} and updated val hubness_prior.npy")


if __name__ == "__main__":
    main()
