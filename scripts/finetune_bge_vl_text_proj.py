"""Fast end-to-end Text-Tower + Visual/Text-Projection fine-tuning for BAAI/BGE-VL-large on CIRR.

Caches the frozen ViT-L vision_model pooler_output ([N, 1024]) once, then fine-tunes:
  - All 12 Transformer layers of model.text_model
  - model.text_projection & model.visual_projection & model.logit_scale
with explicit CIRR img_set Hard Negatives + cosine margin in ~15s/epoch on a 4GB GPU.
Saves a standard HuggingFace CLIPModel checkpoint compatible with loader='bge_vl'.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

from cir.data import CIRQuery, ImageCatalog, load_cirr_corpus, load_cirr_queries
from cir.eval import evaluate_predictions
from cir.index import NumpyIndex, apply_inverted_softmax

MAX_HARD_NEGS = 6


def _cache_vision_pooler(
    model: CLIPModel,
    processor: CLIPProcessor,
    catalog: ImageCatalog,
    cache_dir: Path,
    device: str,
    batch_size: int = 64,
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Extract or load cached vision_model(...).pooler_output [N, 1024]."""
    pool_file = cache_dir / "vision_pooler.npy"
    ids_file = cache_dir / "image_ids.json"
    if pool_file.exists() and ids_file.exists():
        mat = np.load(pool_file)
        ids = json.loads(ids_file.read_text(encoding="utf-8"))
        return mat, ids, {iid: i for i, iid in enumerate(ids)}

    model.eval()
    ids = catalog.image_ids
    chunks: list[np.ndarray] = []
    total = len(ids)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            batch_ids = ids[start : start + batch_size]
            imgs = []
            for iid in batch_ids:
                with Image.open(catalog.get_path(iid)) as im:
                    imgs.append(im.convert("RGB"))
            pix = processor.image_processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda"), dtype=torch.float16):
                v_out = model.vision_model(pixel_values=pix, return_dict=True)
                pooled = v_out.pooler_output.float()
            chunks.append(pooled.cpu().numpy().astype(np.float32))
            if (start // batch_size + 1) % 50 == 0 or start + batch_size >= total:
                print(f"  Cached vision pooler [{min(start + batch_size, total)}/{total}]")

    mat = np.concatenate(chunks, axis=0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(pool_file, mat)
    ids_file.write_text(json.dumps(ids), encoding="utf-8")
    return mat, ids, {iid: i for i, iid in enumerate(ids)}


class _CachedPoolerCIRRDataset(Dataset):
    def __init__(
        self,
        queries: list[CIRQuery],
        pool_mat: np.ndarray,
        id_to_row: dict[str, int],
    ):
        self.pool_mat = pool_mat
        self.items: list[tuple[int, str, int, list[int]]] = []
        for q in queries:
            if not q.reference_ids or not q.target_ids:
                continue
            rid, tid = q.reference_ids[0], q.target_ids[0]
            if rid not in id_to_row or tid not in id_to_row:
                continue
            r_row = id_to_row[rid]
            t_row = id_to_row[tid]
            neg_rows = [
                id_to_row[m]
                for m in q.group_ids
                if m not in (rid, tid) and m in id_to_row
            ][:MAX_HARD_NEGS]
            self.items.append((r_row, q.modification_text, t_row, neg_rows))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        r_row, text, t_row, neg_rows = self.items[idx]
        ref_v = self.pool_mat[r_row]
        tgt_v = self.pool_mat[t_row]
        dim = ref_v.shape[0]
        hn_v = np.zeros((MAX_HARD_NEGS, dim), dtype=np.float32)
        hn_m = np.zeros(MAX_HARD_NEGS, dtype=bool)
        for i, nr in enumerate(neg_rows):
            hn_v[i] = self.pool_mat[nr]
            hn_m[i] = True
        return ref_v, text, tgt_v, hn_v, hn_m


@torch.no_grad()
def _eval_val(
    model: CLIPModel,
    processor: CLIPProcessor,
    va_pool: np.ndarray,
    va_ids: list[str],
    va_queries: list[CIRQuery],
    device: str,
) -> tuple[dict[str, float], NumpyIndex]:
    model.eval()
    va_pool_t = torch.from_numpy(va_pool).to(device)
    raw_gal = model.visual_projection(va_pool_t).float()
    norms = raw_gal.norm(dim=-1).cpu().numpy().astype(np.float32)
    norm_gal = F.normalize(raw_gal, dim=-1).cpu().numpy().astype(np.float32)
    raw_gal_np = raw_gal.cpu().numpy().astype(np.float32)

    index = NumpyIndex(mat=norm_gal, image_ids=va_ids, raw_norms=norms)
    valid_qs = [
        q
        for q in va_queries
        if q.reference_ids and q.target_ids and q.reference_ids[0] in index.id_to_row
    ]

    texts = [q.modification_text for q in valid_qs]
    txt_chunks: list[np.ndarray] = []
    for start in range(0, len(texts), 128):
        toks = processor.tokenizer(
            texts[start : start + 128],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(device)
        t_out = model.text_model(**toks, return_dict=True)
        t_emb = model.text_projection(t_out.pooler_output).float()
        txt_chunks.append(t_emb.cpu().numpy().astype(np.float32))
    raw_txts = np.concatenate(txt_chunks, axis=0)

    preds: dict[str, list[str]] = {}
    for q, r_txt in zip(valid_qs, raw_txts):
        r_img = raw_gal_np[index.id_to_row[q.reference_ids[0]]]
        q_vec = r_img + r_txt
        q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-12)
        ids, _ = index.search_ids(q_vec.astype(np.float32), k=50, exclude_ids=q.reference_ids)
        preds[q.query_id] = ids

    gt = {q.query_id: q.target_ids for q in valid_qs}
    return evaluate_predictions(preds, gt, ks=(1, 5, 10, 25, 50)), index


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Text+Projection fine-tuning of BGE-VL-large.")
    parser.add_argument("--base-model", default="BAAI/BGE-VL-large")
    parser.add_argument("--cirr-root", default="data/cirr")
    parser.add_argument("--cache-dir", default="artifacts/bge_vl_pooler_cache")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr-text", type=float, default=1.5e-5)
    parser.add_argument("--lr-proj", type=float, default=5e-5)
    parser.add_argument("--hard-neg-margin", type=float, default=0.05)
    parser.add_argument("--output-dir", default="artifacts/bge_vl_finetuned")
    parser.add_argument("--val-index-out", default="artifacts/bge_vl_ft_val_index")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(args.base_model)
    model = CLIPModel.from_pretrained(args.base_model, torch_dtype=torch.float32).to(device)

    train_cat = load_cirr_corpus(args.cirr_root, split="train")
    train_qs = load_cirr_queries(args.cirr_root, split="train")
    val_cat = load_cirr_corpus(args.cirr_root, split="val")
    val_qs = load_cirr_queries(args.cirr_root, split="val")

    cache_root = Path(args.cache_dir)
    print("Preparing frozen vision_model pooler cache...")
    tr_pool, _, tr_map = _cache_vision_pooler(model, processor, train_cat, cache_root / "train", device)
    va_pool, va_ids, _ = _cache_vision_pooler(model, processor, val_cat, cache_root / "val", device)

    # Offload frozen vision_model to CPU during text+projection training to save ~1.25 GB VRAM
    model.vision_model.to("cpu")
    model.gradient_checkpointing_enable()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Freeze vision_model; unfreeze entire text_model + visual_projection + text_projection + logit_scale
    for p in model.vision_model.parameters():
        p.requires_grad_(False)
    for p in model.text_model.parameters():
        p.requires_grad_(True)
    for p in model.visual_projection.parameters():
        p.requires_grad_(True)
    for p in model.text_projection.parameters():
        p.requires_grad_(True)
    model.logit_scale.requires_grad_(True)

    ds = _CachedPoolerCIRRDataset(train_qs, tr_pool, tr_map)

    def _collate(batch):
        refs, txts, tgts, hns, hn_ms = zip(*batch)
        toks = processor.tokenizer(
            list(txts), padding=True, truncation=True, max_length=77, return_tensors="pt"
        )
        return (
            torch.from_numpy(np.stack(refs)),
            toks,
            torch.from_numpy(np.stack(tgts)),
            torch.from_numpy(np.stack(hns)),
            torch.from_numpy(np.stack(hn_ms)),
        )

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=_collate)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.text_model.parameters()), "lr": args.lr_text},
            {
                "params": list(model.visual_projection.parameters())
                + list(model.text_projection.parameters())
                + [model.logit_scale],
                "lr": args.lr_proj,
            },
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(loader))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    init_metrics, _ = _eval_val(model, processor, va_pool, va_ids, val_qs, device)
    best_r1 = init_metrics["Recall@1"]
    print(
        f"Initial Zero-shot Val: R@1={init_metrics['Recall@1']:.4f} "
        f"R@5={init_metrics['Recall@5']:.4f} R@10={init_metrics['Recall@10']:.4f} "
        f"mAP@10={init_metrics['mAP@10']:.4f}"
    )

    out_dir = Path(args.output_dir)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for b_ref, toks, b_tgt, b_hn, b_hn_m in loader:
            b_ref = b_ref.to(device)
            toks = {k: v.to(device) for k, v in toks.items()}
            b_tgt = b_tgt.to(device)
            b_hn = b_hn.to(device)
            b_hn_m = b_hn_m.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda"), dtype=torch.float16):
                raw_ref = model.visual_projection(b_ref)
                raw_tgt = model.visual_projection(b_tgt)
                raw_hn = model.visual_projection(b_hn)
                t_out = model.text_model(**toks, return_dict=True)
                raw_txt = model.text_projection(t_out.pooler_output)

                composed = F.normalize(raw_ref.float() + raw_txt.float(), dim=-1)
                tgt_n = F.normalize(raw_tgt.float(), dim=-1)
                hn_n = F.normalize(raw_hn.float(), dim=-1)

                scale = model.logit_scale.float().exp().clamp(max=100.0)
                batch_logits = scale * (composed @ tgt_n.t())
                hn_sim = torch.einsum("bd,bmd->bm", composed, hn_n) + args.hard_neg_margin
                hn_logits = (scale * hn_sim).masked_fill(~b_hn_m, -1e4)

                full_logits = torch.cat([batch_logits, hn_logits], dim=1)
                labels = torch.arange(batch_logits.size(0), device=device)
                loss = (
                    0.85 * F.cross_entropy(full_logits, labels)
                    + 0.15 * F.cross_entropy(batch_logits.t(), labels)
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        metrics, val_idx = _eval_val(model, processor, va_pool, va_ids, val_qs, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss / len(loader):.4f} | "
            f"R@1={metrics['Recall@1']:.4f} R@5={metrics['Recall@5']:.4f} "
            f"R@10={metrics['Recall@10']:.4f} R@50={metrics['Recall@50']:.4f} "
            f"mAP@10={metrics['mAP@10']:.4f}"
        )
        if metrics["Recall@1"] > best_r1:
            best_r1 = metrics["Recall@1"]
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)

            # Build Train QueryBank & QB-Norm prior for the new best val index
            with torch.no_grad():
                tr_qb_chunks = []
                for b_ref, toks, _, _, _ in loader:
                    raw_r = model.visual_projection(b_ref.to(device)).float()
                    t_o = model.text_model(**{k: v.to(device) for k, v in toks.items()}, return_dict=True)
                    raw_t = model.text_projection(t_o.pooler_output).float()
                    tr_qb_chunks.append(F.normalize(raw_r + raw_t, dim=-1).cpu().numpy())
                tr_qb = np.concatenate(tr_qb_chunks, axis=0)
            val_idx.hubness_prior = apply_inverted_softmax(tr_qb, val_idx.mat, temperature=20.0)
            val_idx.save(args.val_index_out)
            print(f"  -> Saved new best BGE-VL (R@1={best_r1:.4f}) -> {out_dir} & index -> {args.val_index_out}")


if __name__ == "__main__":
    main()
