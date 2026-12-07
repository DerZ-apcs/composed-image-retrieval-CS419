"""Transformer‑based BLIP‑2 reranker — ITC (contrastive) or ITM (matching) head.

The class implements the ``ImageTextReranker`` protocol. It lazily loads the
model on the first ``load()`` call. Inference is performed in FP16 on CUDA when
available, otherwise FP32 on CPU.

``mode`` selects which BLIP‑2 head scores each (image, text) pair:

* ``"itm"`` — passes ``use_image_text_matching_head=True``. The model runs
  bidirectional cross-attention between the query tokens and the text, and
  returns a 2‑way logit ``(batch, 2)``; column 1 is P(match).
* ``"itc"`` — passes ``use_image_text_matching_head=False`` (the model
  default). Image and text are encoded independently and compared by cosine
  similarity, returning an all‑pairs matrix ``(batch, batch)``; the matched
  pair for row *i* sits on the diagonal because every row is scored against
  the same query text.

Output shapes are validated explicitly for each mode — nothing is inferred by
probing attribute names or guessing from tensor rank. An unexpected shape
raises immediately with the mode and the shape that was actually seen, instead
of being silently coerced.

The implementation follows the OOM‑retry policy described in the task.
"""

from __future__ import annotations

import time
import threading
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch
from PIL import Image

from cir.rerank.base import (
    ImageTextReranker,
    RerankCandidate,
    RerankResult,
)

# Transformers imports are only made when this module is imported – the caller
# ensures that the library is available.
from transformers import AutoProcessor, Blip2ForImageTextRetrieval

VALID_MODES = ("itc", "itm")

# score_kind reported to the caller, keyed by mode.
_SCORE_KIND = {
    "itm": "blip2_itm_probability",
    "itc": "blip2_itc_sigmoid_cosine",
}


class TransformersBLIP2Reranker:
    """BLIP‑2 reranker using ``Blip2ForImageTextRetrieval``.

    Parameters
    ----------
    model_name: str
        Model checkpoint identifier.
    device: str
        ``"cuda"`` or ``"cpu"``.
    dtype: str
        ``"float16"`` or ``"float32"``.
    batch_size: int
        Preferred batch size; the implementation will halve on OOM.
    mode: str
        ``"itc"`` or ``"itm"`` — which BLIP‑2 head to run. See module
        docstring. Validated eagerly; an unknown value raises ``ValueError``
        in the constructor rather than failing later at inference time.
    """

    def __init__(
        self,
        model_name: str = "Salesforce/blip2-itm-vit-g-coco",
        device: str = "cpu",
        dtype: str = "float32",
        batch_size: int = 1,
        mode: str = "itm",
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(
                f"rerank mode must be one of {VALID_MODES}, got {mode!r}")
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.configured_batch_size = max(1, int(batch_size))
        self.mode = mode
        self._model = None  # type: ignore[assignment]
        self._processor = None  # type: ignore[assignment]
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._load_error: str | None = None

    # ---------------------------------------------------------------------
    # Lifecycle
    # ---------------------------------------------------------------------
    @property
    def loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> "TransformersBLIP2Reranker":
        """Load the model and processor.

        This method is idempotent and thread‑safe.
        """
        if self.loaded:
            return self
        with self._load_lock:
            if self.loaded:
                return self
            try:
                self._processor = AutoProcessor.from_pretrained(self.model_name)
                self._model = Blip2ForImageTextRetrieval.from_pretrained(
                    self.model_name
                )
                # Move model to device and dtype.
                torch_dtype = torch.float16 if self.dtype == "float16" else torch.float32
                self._model = self._model.to(self.device, dtype=torch_dtype)
                self._model.eval()
            except Exception as e:
                self._load_error = f"{type(e).__name__}: {e}"
                raise RuntimeError(self._load_error) from e
        return self

    def with_mode(self, mode: str) -> "TransformersBLIP2Reranker":
        """New instance scoring with another head, sharing the loaded weights.

        ITC and ITM are two heads of the same ``Blip2ForImageTextRetrieval``;
        only the ``use_image_text_matching_head`` flag differs per call. The
        returned instance holds no extra GPU memory.
        """
        if not self.loaded:
            raise RuntimeError("with_mode() needs a loaded reranker")
        other = TransformersBLIP2Reranker(
            model_name=self.model_name, device=self.device, dtype=self.dtype,
            batch_size=self.configured_batch_size, mode=mode)
        other._model = self._model
        other._processor = self._processor
        return other

    # ---------------------------------------------------------------------
    # Scoring helpers
    # ---------------------------------------------------------------------
    def _score_batch(
        self, texts: List[str], images: List[Image.Image]
    ) -> np.ndarray:
        """Score a single batch and return a NumPy ``float32`` array of length B.

        Passes ``use_image_text_matching_head`` explicitly according to
        ``self.mode`` — the model default (``False``) silently runs ITC, so
        this flag must never be left implicit. Reads ``output.logits_per_image``
        directly (no attribute probing) and validates its shape against what
        each mode is contractually expected to produce. A shape outside that
        contract raises ``RuntimeError`` with the mode and the shape observed;
        it is never squeezed, guessed, or coerced into working.
        """
        inputs = self._processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        batch_size = len(images)
        with torch.inference_mode():
            output = self._model(
                **inputs,
                use_image_text_matching_head=(self.mode == "itm"),
            )

            if not hasattr(output, "logits_per_image"):
                raise RuntimeError(
                    f"Blip2ForImageTextRetrieval output has no logits_per_image "
                    f"(mode={self.mode!r}). Available fields: "
                    f"{list(output.keys()) if hasattr(output, 'keys') else dir(output)}"
                )
            raw = output.logits_per_image

            if self.mode == "itm":
                if tuple(raw.shape) != (batch_size, 2):
                    raise RuntimeError(
                        f"blip2 itm: expected logits_per_image shape "
                        f"({batch_size}, 2), got {tuple(raw.shape)}. "
                        f"model={self.model_name}, transformers may have "
                        f"changed output shape for use_image_text_matching_head=True."
                    )
                probs_match = torch.softmax(raw, dim=1)[:, 1]
            else:  # mode == "itc"
                if tuple(raw.shape) != (batch_size, batch_size):
                    raise RuntimeError(
                        f"blip2 itc: expected logits_per_image shape "
                        f"({batch_size}, {batch_size}), got {tuple(raw.shape)}. "
                        f"model={self.model_name}, transformers may have "
                        f"changed output shape for the contrastive head."
                    )
                # texts == [query] * batch_size, so the matching pair for row i
                # is column i — the diagonal of the all-pairs matrix.
                probs_match = torch.sigmoid(raw.diagonal())

        probs = probs_match.cpu().numpy().astype(np.float32)
        return probs

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "model_name": self.model_name,
            "device": self.device,
            "dtype": self.dtype,
            "configured_batch_size": self.configured_batch_size,
            "mode": self.mode,
            "load_error": self._load_error,
        }

    def rerank(
        self,
        query: str,
        candidates: List[RerankCandidate],
        top_k: int,
    ) -> RerankResult:
        if not self.loaded:
            raise RuntimeError("Reranker not loaded")

        start_time = time.time()
        warnings: List[str] = []
        effective_batch = self.configured_batch_size
        # Prepare lists for scoring.
        texts = [query] * len(candidates)
        images: List[Image.Image] = []
        candidate_idxs: List[int] = []
        retrieval_scores: List[float] = []
        retrieval_ranks: List[int] = []
        metadata_map: Dict[int, Any] = {}

        for cand in candidates:
            try:
                img = Image.open(cand.image_path).convert("RGB")
                images.append(img)
            except Exception as e:
                warnings.append(
                    f"failed to load image {cand.image_path}: {type(e).__name__}"
                )
                # Use placeholder image (black) to keep alignment.
                images.append(Image.new("RGB", (224, 224)))
            candidate_idxs.append(cand.candidate_idx)
            retrieval_scores.append(cand.retrieval_score)
            retrieval_ranks.append(cand.retrieval_rank)
            metadata_map[cand.candidate_idx] = cand.metadata

        # OOM‑retry loop.
        while True:
            try:
                # Score in batches.
                batch_scores = []
                for i in range(0, len(images), effective_batch):
                    batch_texts = texts[i : i + effective_batch]
                    batch_imgs = images[i : i + effective_batch]
                    batch_scores.append(self._score_batch(batch_texts, batch_imgs))
                scores = np.concatenate(batch_scores)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if effective_batch == 1:
                    raise  # re‑raise – caller will handle fail‑open.
                effective_batch = max(1, effective_batch // 2)
                warnings.append(
                    f"CUDA OOM – reducing batch size to {effective_batch}"
                )
        # Determine ordering – higher probability means more relevant.
        order = np.argsort(-scores)  # descending
        ordered_idxs = np.array(candidate_idxs)[order]
        ordered_scores = scores[order]
        # Trim to top_k.
        ordered_idxs = ordered_idxs[:top_k]
        ordered_scores = ordered_scores[:top_k]
        # Build details per candidate.
        details: Dict[int, Dict[str, Any]] = {}
        for idx, candidate_idx in enumerate(ordered_idxs):
            details[int(candidate_idx)] = {
                "retrieval_score": retrieval_scores[order[idx]],
                "retrieval_rank": retrieval_ranks[order[idx]],
            }

        latency_ms = (time.time() - start_time) * 1000.0
        return RerankResult(
            rows=ordered_idxs,
            scores=ordered_scores,
            details=details,
            selected_metadata={int(r): metadata_map[int(r)] for r in ordered_idxs},
            score_kind=_SCORE_KIND[self.mode],
            mode=self.mode,
            backend="transformers_blip2",
            model_name=self.model_name,
            latency_ms=latency_ms,
            effective_batch_size=effective_batch,
            warnings=warnings,
        )

# Export name for ``factory`` import.
__all__ = ["TransformersBLIP2Reranker"]
