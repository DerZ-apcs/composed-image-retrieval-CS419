"""Fine-tune Stage-2 Triplet CIR Reranker LoRA on Qwen2-VL-2B (Shared-Backbone Dual-LoRA).

Designed for Colab L4 (24GB) or T4 (16GB, with --qlora):
  - Compact visual tokens (min=64, max=160) for fast training & PinPoint inference
  - Trains on Stage-1 Hard Negatives (artifacts/reranker_train_triplets.jsonl)
  - Question-format & Multi-image augmentation to prevent CIRR overfitting and generalize to PinPoint
  - Saves lightweight LoRA adapter (~30MB) compatible with Qwen2VLCIRReranker(lora_checkpoint=...)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cir.data import load_cirr_corpus

QUESTION_TEMPLATES = (
    "{text}",
    "Can you find an image that applies this change: {text}?",
    "Which image shows the reference modified so that: {text}?",
    "Find me this item with the following adjustment: {text}",
)


class _RerankGroupDataset(Dataset):
    """Yields (ref_paths, query_text, cand_paths=[pos, neg1, ...]) groups."""

    def __init__(
        self,
        triplets_jsonl: str | Path,
        cirr_root: str | Path,
        num_negatives: int = 3,
        multi_image_prob: float = 0.15,
        question_prob: float = 0.25,
    ):
        self.catalog = load_cirr_corpus(cirr_root, split="train")
        self.num_negatives = int(num_negatives)
        self.multi_image_prob = float(multi_image_prob)
        self.question_prob = float(question_prob)
        self.records: list[dict] = []
        for line in Path(triplets_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("hard_negative_ids"):
                self.records.append(rec)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        ref_ids = list(rec["reference_ids"])
        pos_id = rec["positive_id"]
        neg_pool = list(rec["hard_negative_ids"])
        group_ids = [
            g for g in rec.get("group_ids", []) if g not in ref_ids and g != pos_id
        ]

        # Multi-image augmentation (matches PinPoint 13.4% multi-image queries)
        if len(ref_ids) == 1 and group_ids and random.random() < self.multi_image_prob:
            extra_ref = random.choice(group_ids)
            ref_ids.append(extra_ref)

        # Sample negatives (prefer Stage-1 mistakes, pad if fewer than num_negatives)
        if len(neg_pool) >= self.num_negatives:
            chosen_negs = random.sample(neg_pool, self.num_negatives)
        else:
            chosen_negs = list(neg_pool)
            while len(chosen_negs) < self.num_negatives:
                chosen_negs.append(random.choice(neg_pool))

        text = str(rec["modification_text"]).strip()
        if random.random() < self.question_prob:
            tmpl = random.choice(QUESTION_TEMPLATES[1:])
            text = tmpl.format(text=text)

        ref_paths = [self.catalog.get_path(r) for r in ref_ids]
        cand_paths = [self.catalog.get_path(pos_id)] + [self.catalog.get_path(n) for n in chosen_negs]
        return ref_paths, text, cand_paths


def _open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _build_prompt(n_refs: int, query_text: str) -> str:
    ref_tags = " ".join("<|vision_start|><|image_pad|><|vision_end|>" for _ in range(n_refs))
    user_msg = (
        f"Reference image(s): {ref_tags}\n"
        f"Candidate image: <|vision_start|><|image_pad|><|vision_end|>\n"
        f"Modification request: {query_text}\n"
        "Does the Candidate image satisfy all visual details kept from the Reference "
        "image(s) while accurately applying the Modification request? "
        "Answer with a single word: Yes or No."
    )
    return (
        "<|im_start|>system\nYou are a strict visual retrieval judge.<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Stage-2 Qwen2-VL-2B Reranker LoRA.")
    parser.add_argument("--base-model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--triplets-jsonl", default="artifacts/reranker_train_triplets.jsonl")
    parser.add_argument("--cirr-root", default="data/cirr")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--groups-per-step", type=int, default=2, help="Queries per micro-batch")
    parser.add_argument("--num-negatives", type=int, default=3, help="Hard negatives per query (1+N cands)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--min-image-tokens", type=int, default=64)
    parser.add_argument("--max-image-tokens", type=int, default=160)
    parser.add_argument("--multi-image-prob", type=float, default=0.15)
    parser.add_argument("--question-prob", type=float, default=0.25)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="artifacts/qwen2vl_reranker_lora")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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
    processor.tokenizer.padding_side = "left"
    yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]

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

    ds = _RerankGroupDataset(
        triplets_jsonl=args.triplets_jsonl,
        cirr_root=args.cirr_root,
        num_negatives=args.num_negatives,
        multi_image_prob=args.multi_image_prob,
        question_prob=args.question_prob,
    )
    group_size = 1 + args.num_negatives

    def _collate(batch):
        prompts: list[str] = []
        flat_imgs: list[Image.Image] = []
        for ref_paths, text, cand_paths in batch:
            ref_imgs = [_open_rgb(p) for p in ref_paths]
            prompt = _build_prompt(len(ref_imgs), text)
            for cp in cand_paths:
                prompts.append(prompt)
                flat_imgs.extend(ref_imgs)
                flat_imgs.append(_open_rgb(cp))
        inputs = processor(text=prompts, images=flat_imgs, padding=True, return_tensors="pt")
        return inputs, len(batch)

    loader = DataLoader(
        ds,
        batch_size=args.groups_per_step,
        shuffle=True,
        num_workers=2,
        drop_last=True,
        collate_fn=_collate,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    total_opt_steps = max(1, (len(loader) * args.epochs) // args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

    out_dir = Path(args.output_dir)
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running = 0.0
        for step, (inputs, n_groups) in enumerate(loader, start=1):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=compute_dtype):
                out = model(**inputs, return_dict=True)
                last_logits = out.logits[:, -1, :]
                yn_diff = (last_logits[:, yes_id] - last_logits[:, no_id]).float()
                grouped = yn_diff.view(n_groups, group_size)
                # Positive is always index 0 in each group -> Listwise CrossEntropy + BCE
                targets_ce = torch.zeros(n_groups, dtype=torch.long, device=device)
                loss_listwise = F.cross_entropy(grouped, targets_ce)
                bce_labels = torch.zeros_like(grouped)
                bce_labels[:, 0] = 1.0
                loss_bce = F.binary_cross_entropy_with_logits(grouped, bce_labels)
                loss = (0.7 * loss_listwise + 0.3 * loss_bce) / args.grad_accum

            scaler.scale(loss).backward()
            running += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    ckpt = out_dir / f"step_{global_step}"
                    model.save_pretrained(ckpt)
                    print(f"  Saved intermediate LoRA -> {ckpt}")

            if step % 100 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{args.epochs} [{step}/{len(loader)}] loss={running / step:.4f}")

        model.save_pretrained(out_dir / f"epoch_{epoch}")
        model.save_pretrained(out_dir)
        print(f"Saved Reranker LoRA -> {out_dir}")


if __name__ == "__main__":
    main()
