"""LoRA / QLoRA fine-tuning of Alibaba-NLP/gme-Qwen2-VL-2B-Instruct on CIRR with img_set Hard Negatives.

Supports:
  - Standard fp16/bf16 LoRA on 16GB+ GPUs (e.g. Kaggle 2xT4 / Colab T4, L4, A100)
  - 4-bit NF4 QLoRA (--qlora) for 4GB-8GB consumer GPUs
Saves lightweight LoRA adapter weights (~30MB) to --output-dir, ready for configs/gme_qwen2vl.yaml.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cir.data import CIRQuery, ImageCatalog, load_cirr_corpus, load_cirr_queries
from cir.encoders.gme_qwen2vl import DEFAULT_CIR_INSTRUCTION, DEFAULT_SYSTEM_INSTRUCTION


class _CIRRMLLMDataset(Dataset):
    def __init__(self, queries: list[CIRQuery], catalog: ImageCatalog):
        self.catalog = catalog
        self.items: list[tuple[Path, str, Path, list[Path]]] = []
        for q in queries:
            if not q.reference_ids or not q.target_ids:
                continue
            rid, tid = q.reference_ids[0], q.target_ids[0]
            if rid not in catalog.id_to_path or tid not in catalog.id_to_path:
                continue
            negs = [
                catalog.get_path(m)
                for m in q.group_ids
                if m not in (rid, tid) and m in catalog.id_to_path
            ]
            self.items.append((catalog.get_path(rid), q.modification_text, catalog.get_path(tid), negs))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        ref_p, txt, tgt_p, negs = self.items[idx]
        neg_p = random.choice(negs) if negs else ref_p
        return ref_p, txt, tgt_p, neg_p, len(negs) > 0


def _fmt(instruction: str, user_body: str) -> str:
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{user_body}<|im_end|>\n"
        f"<|im_start|>assistant\n<|endoftext|>"
    )


def _open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _pool_last_token(backbone, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    outputs = backbone(**inputs, return_dict=True)
    hidden = outputs.last_hidden_state
    seq_lens = inputs["attention_mask"].sum(dim=1) - 1
    b_idx = torch.arange(hidden.size(0), device=hidden.device)
    return F.normalize(hidden[b_idx, seq_lens].float(), p=2, dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune GME-Qwen2-VL-2B on CIRR.")
    parser.add_argument("--base-model", default="Alibaba-NLP/gme-Qwen2-VL-2B-Instruct")
    parser.add_argument("--cirr-root", default="data/cirr")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.03)
    parser.add_argument("--hard-neg-margin", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--min-image-tokens", type=int, default=64)
    parser.add_argument("--max-image-tokens", type=int, default=256)
    parser.add_argument("--qlora", action="store_true", help="Use 4-bit NF4 quantization")
    parser.add_argument("--output-dir", default="artifacts/gme_qwen2vl_lora")
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    processor = AutoProcessor.from_pretrained(
        args.base_model,
        min_pixels=args.min_image_tokens * 28 * 28,
        max_pixels=args.max_image_tokens * 28 * 28,
    )
    processor.tokenizer.padding_side = "right"

    q_cfg = None
    if args.qlora:
        q_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=compute_dtype,
        quantization_config=q_cfg,
        device_map="auto" if args.qlora else None,
    )
    if args.qlora:
        model = prepare_model_for_kbit_training(model)
    else:
        model.to(device)
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_cat = load_cirr_corpus(args.cirr_root, split="train")
    train_qs = load_cirr_queries(args.cirr_root, split="train")
    ds = _CIRRMLLMDataset(train_qs, train_cat)

    def _collate(batch):
        ref_ps, txts, tgt_ps, neg_ps, has_negs = zip(*batch)
        q_prompts = [
            _fmt(DEFAULT_CIR_INSTRUCTION, f"<|vision_start|><|image_pad|><|vision_end|>{t}")
            for t in txts
        ]
        c_prompts = [
            _fmt(DEFAULT_SYSTEM_INSTRUCTION, "<|vision_start|><|image_pad|><|vision_end|>")
            for _ in range(len(tgt_ps) * 2)
        ]
        q_imgs = [_open_rgb(p) for p in ref_ps]
        c_imgs = [_open_rgb(p) for p in list(tgt_ps) + list(neg_ps)]

        q_in = processor(text=q_prompts, images=q_imgs, padding=True, truncation=True, max_length=768, return_tensors="pt")
        c_in = processor(text=c_prompts, images=c_imgs, padding=True, truncation=True, max_length=512, return_tensors="pt")
        return q_in, c_in, torch.tensor(has_negs, dtype=torch.bool)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, collate_fn=_collate)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    total_steps = max(1, (len(loader) * args.epochs) // args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

    backbone = model.base_model.model.model
    out_dir = Path(args.output_dir)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running = 0.0
        for step, (q_in, c_in, has_negs) in enumerate(loader, start=1):
            bsz = has_negs.size(0)
            q_in = {k: v.to(device) for k, v in q_in.items()}
            c_in = {k: v.to(device) for k, v in c_in.items()}
            has_negs = has_negs.to(device)

            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=compute_dtype):
                q_emb = _pool_last_token(backbone, q_in)
                c_emb = _pool_last_token(backbone, c_in)
                tgt_emb, neg_emb = c_emb.split(bsz, dim=0)

                inv_tau = 1.0 / args.temperature
                logits_b = inv_tau * (q_emb @ tgt_emb.t())
                hn_sim = (q_emb * neg_emb).sum(dim=-1, keepdim=True) + args.hard_neg_margin
                hn_logits = torch.where(has_negs.unsqueeze(1), inv_tau * hn_sim, torch.full_like(hn_sim, -1e4))
                full_logits = torch.cat([logits_b, hn_logits], dim=1)
                labels = torch.arange(bsz, device=device)
                loss = F.cross_entropy(full_logits, labels) / args.grad_accum

            scaler.scale(loss).backward()
            running += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step % 50 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{args.epochs} [{step}/{len(loader)}] loss={running / step:.4f}")

        epoch_dir = out_dir / f"epoch_{epoch}"
        model.save_pretrained(epoch_dir)
        model.save_pretrained(out_dir)
        print(f"Saved LoRA adapter -> {out_dir}")


if __name__ == "__main__":
    main()
