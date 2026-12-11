"""Triplet Cross-Attention CIR Reranker using Qwen2-VL-2B (sees Ref + Text + Candidate)."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from cir.rerank.base import RerankCandidate, RerankResult


class Qwen2VLCIRReranker:
    """Scores (reference_images, modification_text, candidate_image) via P(Yes | Yes, No)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
        device: str = "cpu",
        dtype: str = "float16",
        batch_size: int = 2,
        min_image_tokens: int = 64,
        max_image_tokens: int = 160,
        load_in_4bit: bool = False,
        lora_checkpoint: str | Path | None = None,
        shared_model: Any | None = None,
        shared_processor: Any | None = None,
    ):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.batch_size = max(1, int(batch_size))
        self.min_image_tokens = int(min_image_tokens)
        self.max_image_tokens = int(max_image_tokens)
        self.load_in_4bit = bool(load_in_4bit)
        self.lora_checkpoint = Path(lora_checkpoint) if lora_checkpoint else None
        self._model = shared_model
        self._processor = shared_processor
        self._yes_id: int | None = None
        self._no_id: int | None = None

    @property
    def model(self):
        return self._model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "backend": "qwen2vl",
            "model_name": self.model_name,
            "device": self.device,
        }

    def load(self) -> "Qwen2VLCIRReranker":
        if self._model is None:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

            min_pixels = self.min_image_tokens * 28 * 28
            max_pixels = self.max_image_tokens * 28 * 28
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            self._processor.tokenizer.padding_side = "left"
            q_cfg = None
            if self.load_in_4bit:
                q_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=getattr(torch, self.dtype),
                )
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=getattr(torch, self.dtype),
                quantization_config=q_cfg,
                device_map="auto" if self.load_in_4bit else None,
            )
            if not self.load_in_4bit:
                model = model.to(self.device)
            if self.lora_checkpoint is not None:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(self.lora_checkpoint))
                if not self.load_in_4bit:
                    model = model.merge_and_unload()
            self._model = model.eval()
            for p in self._model.parameters():
                p.requires_grad_(False)

        tok = self._processor.tokenizer
        self._yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        self._no_id = tok.encode("No", add_special_tokens=False)[0]
        return self

    def _build_prompt(self, n_refs: int, query_text: str) -> str:
        ref_tags = " ".join(
            "<|vision_start|><|image_pad|><|vision_end|>" for _ in range(n_refs)
        )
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

    def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        top_k: int,
    ) -> RerankResult:
        if not self.loaded:
            self.load()
        import torch

        t0 = perf_counter()
        if not candidates:
            return RerankResult(
                rows=np.empty(0, dtype=np.int64),
                scores=np.empty(0, dtype=np.float32),
                details={},
                selected_metadata={},
                score_kind="qwen2vl_yes_prob",
                mode="triplet_yes_no",
                backend="qwen2vl",
                model_name=self.model_name,
                latency_ms=0.0,
                effective_batch_size=self.batch_size,
            )

        # Pre-open reference images once for all candidates
        ref_paths: list[Path] = []
        meta0 = candidates[0].metadata
        if isinstance(meta0, dict) and "reference_paths" in meta0:
            ref_paths = [Path(p) for p in meta0["reference_paths"]]
        ref_imgs = []
        for rp in ref_paths:
            with Image.open(rp) as im:
                ref_imgs.append(im.convert("RGB"))

        prompt = self._build_prompt(len(ref_imgs), query)
        probs_all: list[float] = []

        self._processor.tokenizer.padding_side = "left"
        for start in range(0, len(candidates), self.batch_size):
            chunk = candidates[start : start + self.batch_size]
            prompts_batch: list[str] = []
            flat_imgs: list[Image.Image] = []
            for cand in chunk:
                prompts_batch.append(prompt)
                flat_imgs.extend(ref_imgs)
                with Image.open(cand.image_path) as cim:
                    flat_imgs.append(cim.convert("RGB"))

            inputs = self._processor(
                text=prompts_batch,
                images=flat_imgs,
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                out = self._model(**inputs, return_dict=True)
                last_logits = out.logits[:, -1, :]  # [B, vocab]
                yn = last_logits[:, [self._no_id, self._yes_id]].float()
                yes_prob = torch.softmax(yn, dim=-1)[:, 1]
                probs_all.extend(yes_prob.cpu().tolist())

        scores_arr = np.asarray(probs_all, dtype=np.float32)
        cand_indices = np.asarray([c.candidate_idx for c in candidates], dtype=np.int64)
        order = np.lexsort((cand_indices, -scores_arr))[: max(1, int(top_k))]
        sel_rows = cand_indices[order]
        sel_scores = scores_arr[order]
        elapsed_ms = (perf_counter() - t0) * 1000.0

        details = {
            int(c.candidate_idx): {"qwen2vl_prob": float(s)}
            for c, s in zip(candidates, scores_arr.tolist())
        }
        sel_meta = {
            int(candidates[int(i)].candidate_idx): candidates[int(i)].metadata
            for i in order
        }
        return RerankResult(
            rows=sel_rows,
            scores=sel_scores,
            details=details,
            selected_metadata=sel_meta,
            score_kind="qwen2vl_yes_prob",
            mode="triplet_yes_no",
            backend="qwen2vl",
            model_name=self.model_name,
            latency_ms=elapsed_ms,
            effective_batch_size=self.batch_size,
        )
