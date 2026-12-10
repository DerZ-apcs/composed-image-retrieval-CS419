"""LoRA / QLoRA fine-tuning of Alibaba-NLP/gme-Qwen2-VL-2B-Instruct on CIRR (+ optional LaSCo / triplet datasets).

Supports:
  - Standard fp16/bf16 LoRA on 16GB+ GPUs (e.g. Colab L4 / T4 / A100)
  - 4-bit NF4 QLoRA (--qlora) for 4GB-8GB consumer GPUs
  - Combining CIRR (with img_set hard negatives) + external triplet datasets (e.g. LaSCo 50K)
  - Periodic resumable checkpointing (--save-steps 1000) & --resume-from-checkpoint auto
  - Exact LoRA config parity with P1 (r=16, alpha=32, 7 proj target_modules) for Model Soup merging
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
import yaml

from cir.data import CIRQuery, ImageCatalog, load_cirr_corpus, load_cirr_queries, load_triplet_dataset
from cir.encoders.gme_qwen2vl import DEFAULT_CIR_INSTRUCTION, DEFAULT_SYSTEM_INSTRUCTION

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class _CIRRMLLMDataset(Dataset):
    """Unified dataset for CIRR (with optional group_ids hard negatives) and extra triplet datasets."""

    def __init__(self, sources: list[tuple[list[CIRQuery], ImageCatalog]]):
        self.items: list[tuple[Path, str, Path, list[Path]]] = []
        for queries, catalog in sources:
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
        neg_p = random.choice(negs) if negs else None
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


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    """Return the highest-step checkpoint_<N> directory inside output_dir, or None."""
    if not output_dir.exists():
        return None
    best: tuple[int, Path] | None = None
    for p in output_dir.iterdir():
        if not p.is_dir():
            continue
        m = re.fullmatch(r"checkpoint_(\d+)", p.name)
        if m and (p / "adapter_config.json").exists():
            step = int(m.group(1))
            if best is None or step > best[0]:
                best = (step, p)
    return best[1] if best is not None else None


def prune_old_checkpoints(output_dir: Path, keep_last: int) -> None:
    """Delete older checkpoint_<N> folders, keeping the most recent `keep_last`."""
    if keep_last <= 0 or not output_dir.exists():
        return
    ckpts: list[tuple[int, Path]] = []
    for p in output_dir.iterdir():
        if p.is_dir():
            m = re.fullmatch(r"checkpoint_(\d+)", p.name)
            if m:
                ckpts.append((int(m.group(1)), p))
    ckpts.sort(key=lambda x: x[0])
    for _, old_dir in ckpts[:-keep_last]:
        shutil.rmtree(old_dir, ignore_errors=True)


def build_epoch_indices(n_items: int, seed: int, epoch: int, skip_samples: int = 0) -> list[int]:
    """Deterministic permutation of dataset indices for `epoch`, optionally skipping already-trained samples."""
    g = torch.Generator()
    g.manual_seed(seed + epoch)
    perm = torch.randperm(n_items, generator=g).tolist()
    return perm[skip_samples:]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoRA fine-tune GME-Qwen2-VL-2B on CIRR (+ optional LaSCo).")
    parser.add_argument("--config", default=None, help="Optional YAML config file (CLI flags override YAML)")
    parser.add_argument("--base-model", default="Alibaba-NLP/gme-Qwen2-VL-2B-Instruct")
    parser.add_argument("--cirr-root", default="data/cirr")
    parser.add_argument("--extra-triplet-root", default=None, help="Optional extra dataset root (e.g. data/lasco)")
    parser.add_argument("--extra-triplet-ann", default="lasco_train.json", help="Annotation JSON inside extra root")
    parser.add_argument("--extra-triplet-name", default="lasco", help="Namespace prefix for extra dataset IDs")
    parser.add_argument("--extra-triplet-limit", type=int, default=None, help="Max extra triplets to sample (e.g. 50000)")
    parser.add_argument("--check-extra-files", action="store_true", help="Verify extra triplet image files exist")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.03)
    parser.add_argument("--hard-neg-margin", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--min-image-tokens", type=int, default=64)
    parser.add_argument("--max-image-tokens", type=int, default=256)
    parser.add_argument("--qlora", action="store_true", help="Use 4-bit NF4 quantization")
    parser.add_argument("--save-steps", type=int, default=1000, help="Save resumable checkpoint every N micro-steps (0=off)")
    parser.add_argument("--keep-last-checkpoints", type=int, default=3, help="Keep only last N step checkpoints (0=keep all)")
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Path to checkpoint_<N> dir, or 'auto' to resume latest checkpoint in --output-dir",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-steps", type=int, default=50)
    parser.add_argument("--output-dir", default="artifacts/gme_qwen2vl_lora")
    return parser


def parse_args_with_config(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    pre_args, _ = parser.parse_known_args(argv)
    if pre_args.config:
        cfg_path = Path(pre_args.config)
        raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        flat: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        valid_dests = {a.dest for a in parser._actions}
        defaults = {k.replace("-", "_"): v for k, v in flat.items() if k.replace("-", "_") in valid_dests}
        parser.set_defaults(**defaults)
    return parser.parse_args(argv)


def _save_step_checkpoint(
    ckpt_dir: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    *,
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    running_loss: float,
    seed: int,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    torch.save(
        {
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "global_step": global_step,
            "running_loss": running_loss,
            "seed": seed,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
        },
        ckpt_dir / "trainer_state.pt",
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args_with_config(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check if already completed when using --resume-from-checkpoint auto
    complete_marker = out_dir / "training_complete.json"
    if args.resume_from_checkpoint == "auto" and complete_marker.exists() and (out_dir / "adapter_config.json").exists():
        print(f"Training already completed at {out_dir} (found {complete_marker.name}). Skipping.")
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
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

    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=compute_dtype,
        quantization_config=q_cfg,
        device_map="auto" if args.qlora else None,
    )
    if args.qlora:
        base_model = prepare_model_for_kbit_training(base_model)
    else:
        base_model.to(device)
    base_model.gradient_checkpointing_enable()

    resume_dir: Path | None = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "auto":
            resume_dir = find_latest_checkpoint(out_dir)
        else:
            resume_dir = Path(args.resume_from_checkpoint)
            if not resume_dir.exists():
                raise FileNotFoundError(f"Resume checkpoint not found: {resume_dir}")

    if resume_dir is not None:
        print(f"Resuming LoRA weights from {resume_dir}")
        model = PeftModel.from_pretrained(base_model, str(resume_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=DEFAULT_LORA_TARGET_MODULES,
        )
        model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # Load CIRR train + optional extra triplet dataset (e.g. LaSCo 50K)
    sources: list[tuple[list[CIRQuery], ImageCatalog]] = []
    train_cat = load_cirr_corpus(args.cirr_root, split="train")
    train_qs = load_cirr_queries(args.cirr_root, split="train")
    sources.append((train_qs, train_cat))
    print(f"Loaded CIRR train: {len(train_qs)} queries")

    if args.extra_triplet_root:
        extra_cat, extra_qs = load_triplet_dataset(
            args.extra_triplet_root,
            ann_file=args.extra_triplet_ann,
            name=args.extra_triplet_name,
            limit=args.extra_triplet_limit,
            seed=args.seed,
            check_files=args.check_extra_files,
        )
        sources.append((extra_qs, extra_cat))
        print(f"Loaded extra dataset '{args.extra_triplet_name}': {len(extra_qs)} triplets")

    ds = _CIRRMLLMDataset(sources)
    total_micro_per_epoch = len(ds) // args.batch_size
    print(f"Total combined training triplets: {len(ds)} ({total_micro_per_epoch} micro-steps/epoch, bs={args.batch_size}, accum={args.grad_accum})")

    def _collate(batch):
        ref_ps, txts, tgt_ps, neg_ps, has_negs = zip(*batch)
        q_prompts = [
            _fmt(DEFAULT_CIR_INSTRUCTION, f"<|vision_start|><|image_pad|><|vision_end|>{t}")
            for t in txts
        ]
        active_neg_ps = [p for p, h in zip(neg_ps, has_negs) if h and p is not None]
        c_imgs = [_open_rgb(p) for p in list(tgt_ps) + active_neg_ps]
        c_prompts = [
            _fmt(DEFAULT_SYSTEM_INSTRUCTION, "<|vision_start|><|image_pad|><|vision_end|>")
            for _ in range(len(c_imgs))
        ]
        q_imgs = [_open_rgb(p) for p in ref_ps]

        q_in = processor(text=q_prompts, images=q_imgs, padding=True, truncation=True, max_length=768, return_tensors="pt")
        c_in = processor(text=c_prompts, images=c_imgs, padding=True, truncation=True, max_length=512, return_tensors="pt")
        return q_in, c_in, torch.tensor(has_negs, dtype=torch.bool)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    total_opt_steps = max(1, (total_micro_per_epoch * args.epochs) // args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

    start_epoch = 1
    resume_step_in_epoch = 0
    global_step = 0
    running_start = 0.0

    if resume_dir is not None and (resume_dir / "trainer_state.pt").exists():
        state = torch.load(resume_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"])
        resume_step_in_epoch = int(state["step_in_epoch"])
        global_step = int(state["global_step"])
        running_start = float(state.get("running_loss", 0.0))
        print(f"Restored trainer state: epoch={start_epoch}, step_in_epoch={resume_step_in_epoch}, global_step={global_step}")

    backbone = model.base_model.model.model
    log_file = out_dir / "train_log.jsonl"
    t_train_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        skip_steps = resume_step_in_epoch if epoch == start_epoch else 0
        skip_samples = skip_steps * args.batch_size
        if skip_steps >= total_micro_per_epoch:
            print(f"Epoch {epoch} already finished ({skip_steps}/{total_micro_per_epoch}), advancing.")
            continue

        epoch_indices = build_epoch_indices(len(ds), seed=args.seed, epoch=epoch, skip_samples=skip_samples)
        epoch_ds = Subset(ds, epoch_indices)
        loader = DataLoader(
            epoch_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=True,
            collate_fn=_collate,
        )

        model.train()
        optimizer.zero_grad()
        running = running_start if epoch == start_epoch and skip_steps > 0 else 0.0
        t_last = time.perf_counter()

        for rel_step, (q_in, c_in, has_negs) in enumerate(loader, start=1):
            step = skip_steps + rel_step
            global_step += 1
            bsz = has_negs.size(0)
            q_in = {k: v.to(device) for k, v in q_in.items()}
            c_in = {k: v.to(device) for k, v in c_in.items()}
            has_negs = has_negs.to(device)

            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=compute_dtype):
                q_emb = _pool_last_token(backbone, q_in)
                c_emb = _pool_last_token(backbone, c_in)
                tgt_emb = c_emb[:bsz]

                inv_tau = 1.0 / args.temperature
                logits_b = inv_tau * (q_emb @ tgt_emb.t())
                hn_logits = torch.full((bsz, 1), -1e4, device=device, dtype=logits_b.dtype)
                if has_negs.any():
                    active_neg_emb = c_emb[bsz:]
                    hn_sim = (q_emb[has_negs] * active_neg_emb).sum(dim=-1, keepdim=True) + args.hard_neg_margin
                    hn_logits[has_negs] = (inv_tau * hn_sim).to(logits_b.dtype)

                full_logits = torch.cat([logits_b, hn_logits], dim=1)
                labels = torch.arange(bsz, device=device)
                loss = F.cross_entropy(full_logits, labels) / args.grad_accum

            scaler.scale(loss).backward()
            running += float(loss.item()) * args.grad_accum

            is_last_step = step == total_micro_per_epoch
            if step % args.grad_accum == 0 or is_last_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step % args.log_steps == 0 or is_last_step:
                dt = time.perf_counter() - t_last
                t_last = time.perf_counter()
                avg_loss = running / step
                lr_now = scheduler.get_last_lr()[0]
                peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
                print(
                    f"Epoch {epoch}/{args.epochs} [{step}/{total_micro_per_epoch}] "
                    f"global={global_step} loss={avg_loss:.4f} lr={lr_now:.2e} "
                    f"vram={peak_mb:.0f}MB ({dt:.1f}s)",
                    flush=True,
                )
                try:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    with log_file.open("a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {
                                    "epoch": epoch,
                                    "step": step,
                                    "global_step": global_step,
                                    "loss": round(avg_loss, 6),
                                    "lr": lr_now,
                                    "peak_vram_mb": round(peak_mb, 1),
                                }
                            )
                            + "\n"
                        )
                except OSError as exc:
                    print(f"[warn] could not append to {log_file}: {exc}", flush=True)

            if args.save_steps > 0 and global_step % args.save_steps == 0 and not is_last_step:
                ckpt_dir = out_dir / f"checkpoint_{global_step}"
                _save_step_checkpoint(
                    ckpt_dir,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch=epoch,
                    step_in_epoch=step,
                    global_step=global_step,
                    running_loss=running,
                    seed=args.seed,
                )
                prune_old_checkpoints(out_dir, args.keep_last_checkpoints)
                print(f"Saved resumable checkpoint -> {ckpt_dir}", flush=True)

        epoch_dir = out_dir / f"epoch_{epoch}"
        model.save_pretrained(epoch_dir)
        model.save_pretrained(out_dir)
        print(f"Saved epoch {epoch} LoRA adapter -> {out_dir}", flush=True)

    elapsed_s = time.perf_counter() - t_train_start
    complete_marker.write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "epochs": args.epochs,
                "global_step": global_step,
                "total_samples": len(ds),
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "target_modules": DEFAULT_LORA_TARGET_MODULES,
                "elapsed_sec": round(elapsed_s, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Training complete! Final LoRA adapter saved at {out_dir}")


if __name__ == "__main__":
    main()
