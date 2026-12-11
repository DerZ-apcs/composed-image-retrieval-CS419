"""Stage-2 BLIP-ITM reranking of a first-stage top-K (P4, combos D and F).

The first stage (P4 alone, or the whole ensemble) gives a score matrix over the gallery.
For each query its top-K candidates are scored by BLIP's image-text matching head
(``Salesforce/blip-itm-base-coco``, ~0.22B) against the modification text, then

    final = zscore_K(first_stage) + lambda * zscore_K(itm)

inside the top-K; everything below the top-K keeps its first-stage order. lambda = 0
reproduces the first stage exactly, so lambda is tuned on CIRR dev and can only be
picked > 0 if ITM helps there.

Zero-shot caveat: BLIP-ITM was trained to match captions, while CIR text describes a
change ("make it red"), so the ITM signal alone is weak; it is a fusion term, not a ranker.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Protocol, Sequence

import numpy as np

DEFAULT_ITM_MODEL = "Salesforce/blip-itm-base-coco"


class PairScorer(Protocol):
    def score(self, texts: Sequence[str], image_paths: Sequence[Path],
              q_idx: np.ndarray, img_idx: np.ndarray) -> np.ndarray:
        """Score pairs (texts[q_idx[i]], image_paths[img_idx[i]]); higher = better match."""
        ...


def topk_candidates(scores: np.ndarray, k: int) -> np.ndarray:
    """(N, k) column indices of each row's top-k, best first. -inf columns (masked refs) sort last."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def _zscore(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + eps)


def rerank_scores(first_stage: np.ndarray, cand: np.ndarray, itm: np.ndarray, lam: float | None) -> np.ndarray:
    """Full (N, G) score matrix with the top-K re-ordered; ``lam=None`` means ITM only.

    Top-K entries are lifted above every other column so the rest keeps its first-stage order.
    """
    base_k = np.take_along_axis(first_stage, cand, axis=1)
    finite = np.isfinite(base_k)
    zb = _zscore(np.where(finite, base_k, np.nanmin(np.where(finite, base_k, np.nan)) if finite.any() else 0.0))
    s = _zscore(itm) if lam is None else zb + float(lam) * _zscore(itm)
    out = first_stage.astype(np.float64).copy()
    lift = np.nanmax(np.where(np.isfinite(out), np.abs(out), np.nan)) + 1e3
    s = np.where(finite, s + lift, -np.inf)              # a masked column never comes back
    np.put_along_axis(out, cand, s, axis=1)
    return out


class BlipItmScorer:
    """BLIP (v1) ITM head with each image encoded once: vision features cached, text encoder per pair."""

    def __init__(self, model_name: str = DEFAULT_ITM_MODEL, device: str | None = None,
                 dtype: str = "float16", batch_size: int = 256, image_batch_size: int = 64,
                 num_workers: int = 4) -> None:
        import torch
        from transformers import BlipForImageTextRetrieval, BlipProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if (dtype == "float16" and self.device != "cpu") else torch.float32
        self.model_name = model_name
        self.batch_size, self.image_batch_size, self.num_workers = batch_size, image_batch_size, num_workers
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForImageTextRetrieval.from_pretrained(model_name).to(self.device, self.dtype).eval()
        self.num_params = sum(p.numel() for p in self.model.parameters())
        self.profile: dict = {}

    def _encode_images(self, paths: Sequence[Path]):
        from PIL import Image
        from torch.utils.data import DataLoader

        proc = self.processor.image_processor

        def load(i):
            return proc(images=Image.open(paths[i]).convert("RGB"), return_tensors="pt")["pixel_values"][0]

        loader = DataLoader(range(len(paths)), batch_size=self.image_batch_size, num_workers=self.num_workers,
                            collate_fn=lambda idx: self.torch.stack([load(i) for i in idx]))
        feats = []
        with self.torch.inference_mode():
            for pv in loader:
                emb = self.model.vision_model(pixel_values=pv.to(self.device, self.dtype))[0]
                feats.append(emb)
        return self.torch.cat(feats)                     # (n_img, tokens, dim), kept on device (~0.9 MB/image fp16)

    def score(self, texts, image_paths, q_idx, img_idx) -> np.ndarray:
        torch = self.torch
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = perf_counter()
        img_feats = self._encode_images(image_paths)
        t1 = perf_counter()
        tok = self.processor.tokenizer
        out = np.empty(len(q_idx), dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, len(q_idx), self.batch_size):
                qi, ii = q_idx[s:s + self.batch_size], img_idx[s:s + self.batch_size]
                enc = tok([texts[i] for i in qi], padding=True, truncation=True, max_length=64,
                          return_tensors="pt").to(self.device)
                emb = img_feats[torch.as_tensor(ii, device=img_feats.device)]
                att = torch.ones(emb.shape[:-1], dtype=torch.long, device=emb.device)
                hidden = self.model.text_encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                                 encoder_hidden_states=emb, encoder_attention_mask=att,
                                                 return_dict=False)[0]
                logits = self.model.itm_head(hidden[:, 0, :]).float()
                out[s:s + len(qi)] = torch.log_softmax(logits, dim=1)[:, 1].cpu().numpy()
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t2 = perf_counter()
        n_q = len(set(np.asarray(q_idx).tolist()))
        self.profile = {
            "model": self.model_name, "params_B": round(self.num_params / 1e9, 3),
            "dtype": str(self.dtype).replace("torch.", ""), "device": self.device,
            "num_images": len(image_paths), "num_pairs": int(len(q_idx)), "num_queries": n_q,
            "image_encode_s": round(t1 - t0, 2), "pair_score_s": round(t2 - t1, 2),
            "ms_per_query": round(1000 * (t2 - t0) / max(n_q, 1), 2),
            "peak_vram_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2) if self.device.startswith("cuda") else None,
        }
        return out


__all__ = ["BlipItmScorer", "DEFAULT_ITM_MODEL", "PairScorer", "rerank_scores", "topk_candidates"]
