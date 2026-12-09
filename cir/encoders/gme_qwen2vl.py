"""Native Transformers loader for Alibaba-NLP/gme-Qwen2-VL-2B-Instruct (with optional LoRA)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .encoder import Encoded

DEFAULT_SYSTEM_INSTRUCTION = "You are a helpful assistant."
DEFAULT_CIR_INSTRUCTION = (
    "Find an image that matches the given reference image and modification instruction."
)


class GMEQwen2VLEncoder:
    """Early-fusion MLLM encoder (2.2B params) supporting single/multi-image CIR and LoRA."""

    def __init__(
        self,
        hf_id: str = "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct",
        dim: int = 1536,
        device: str = "cpu",
        dtype: str | None = None,
        min_image_tokens: int = 128,
        max_image_tokens: int = 512,
        max_length: int = 1024,
        cir_instruction: str = DEFAULT_CIR_INSTRUCTION,
        lora_path: str | Path | None = None,
    ):
        self.hf_id = hf_id
        self.loader = "gme_qwen2vl"
        self.dim = int(dim)
        self.device = device
        self.dtype = dtype or ("float16" if str(device).startswith("cuda") else "float32")
        self.min_image_tokens = int(min_image_tokens)
        self.max_image_tokens = int(max_image_tokens)
        self.max_length = int(max_length)
        self.cir_instruction = cir_instruction
        self.lora_path = Path(lora_path) if lora_path else None
        self.model = None
        self.processor = None
        self.warnings: list[str] = []

    def load(self) -> "GMEQwen2VLEncoder":
        if self.model is not None:
            return self
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        min_pixels = self.min_image_tokens * 28 * 28
        max_pixels = self.max_image_tokens * 28 * 28
        self.processor = AutoProcessor.from_pretrained(
            self.hf_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        self.processor.tokenizer.padding_side = "right"

        torch_dtype = getattr(torch, self.dtype)
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.hf_id,
            torch_dtype=torch_dtype,
        )
        if self.lora_path is not None:
            from peft import PeftModel

            base_model = PeftModel.from_pretrained(base_model, str(self.lora_path))
            base_model = base_model.merge_and_unload()

        self.model = base_model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        return self

    def _format_prompt(self, instruction: str, user_content: str) -> str:
        return (
            f"<|im_start|>system\n{instruction}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n<|endoftext|>"
        )

    def _embed_batch(
        self,
        prompts: list[str],
        flat_images: list[Image.Image] | None,
    ) -> np.ndarray:
        if self.model is None:
            self.load()
        import torch
        import torch.nn.functional as F

        inputs = self.processor(
            text=prompts,
            images=flat_images if flat_images else None,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Use inner backbone (.model) directly to skip lm_head vocabulary projection
        backbone = getattr(self.model, "model", self.model)
        with torch.inference_mode():
            outputs = backbone(**inputs, return_dict=True)
            hidden = outputs.last_hidden_state
            attn = inputs["attention_mask"]
            seq_lens = attn.sum(dim=1) - 1
            batch_idx = torch.arange(hidden.size(0), device=hidden.device)
            vecs = hidden[batch_idx, seq_lens].float()
            vecs = F.normalize(vecs, p=2, dim=-1)
        return vecs.cpu().numpy().astype(np.float32)

    def encode(self, texts: str | list[str]) -> Encoded:
        if isinstance(texts, str):
            texts = [texts]
        prompts = [
            self._format_prompt(self.cir_instruction, t)
            for t in texts
        ]
        vecs = self._embed_batch(prompts, flat_images=None)
        return Encoded(vecs=vecs, warnings=list(self.warnings))

    def encode_one(self, text: str) -> Encoded:
        return self.encode([text])

    def encode_images(self, images: list[Image.Image]) -> Encoded:
        if not images:
            return Encoded(vecs=np.empty((0, self.dim), dtype=np.float32))
        prompts = [
            self._format_prompt(
                DEFAULT_SYSTEM_INSTRUCTION,
                "<|vision_start|><|image_pad|><|vision_end|>",
            )
            for _ in images
        ]
        rgb_imgs = [im.convert("RGB") for im in images]
        vecs = self._embed_batch(prompts, flat_images=rgb_imgs)
        return Encoded(vecs=vecs, warnings=list(self.warnings))

    def encode_image(self, image: Image.Image) -> Encoded:
        return self.encode_images([image])

    def encode_composed(
        self,
        reference_paths: Sequence[str | Path],
        modification_text: str,
    ) -> np.ndarray:
        """Early-fusion encoding of 1+ reference images and modification text into [D]."""
        imgs: list[Image.Image] = []
        vision_tags = ""
        for p in reference_paths:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
            vision_tags += "<|vision_start|><|image_pad|><|vision_end|>"
        prompt = self._format_prompt(
            self.cir_instruction,
            f"{vision_tags}{modification_text}",
        )
        vecs = self._embed_batch([prompt], flat_images=imgs if imgs else None)
        return vecs[0]
