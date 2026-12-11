"""Factory for creating a BLIP‑2 reranker based on configuration.

The function ``create_reranker`` reads the relevant ``rerank_*`` keys from the
configuration dict and returns an instantiated object that implements the
``ImageTextReranker`` protocol defined in ``aicsearch.rerank.base``.

Supported backends:
* ``transformers`` – uses the HuggingFace ``Blip2ForImageTextRetrieval`` model.
  This is the only backend ``auto`` resolves to.
* ``lavis`` – not implemented. Selecting it raises ``NotImplementedError``
  with an explicit message rather than the ``ImportError`` that used to leak
  out of a fallback import of a module (``aicsearch.rerank.lavis_blip2``)
  that does not exist in this repo.
"""

from __future__ import annotations

from typing import Any

from cir.rerank.base import ImageTextReranker

# Backend modules are imported lazily inside ``create_reranker`` to avoid
# unnecessary heavy imports when the reranker is disabled.


def create_reranker(cfg: dict[str, Any]) -> ImageTextReranker:
    """Create a reranker instance according to the configuration.

    Supports both nested ``cfg["rerank"]`` (baseline.yaml) and flat
    ``rerank_*`` keys (MARVIS compatibility).
    """
    sub = cfg.get("rerank", {}) if isinstance(cfg.get("rerank"), dict) else {}
    backend = sub.get("backend", cfg.get("rerank_backend", "auto"))
    model_name = sub.get("model", cfg.get("rerank_model", "Salesforce/blip2-itm-vit-g-coco"))
    device = sub.get("device", cfg.get("rerank_device", "auto"))
    dtype = sub.get("dtype", cfg.get("rerank_dtype", "auto"))
    batch_size = int(sub.get("batch_size", cfg.get("rerank_batch_size", 1)))
    mode = sub.get("mode", cfg.get("rerank_mode", "itm"))

    # Resolve ``auto`` choices
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype == "auto":
        dtype = "float16" if device == "cuda" else "float32"

    # Backend selection.
    if backend in ("auto", "transformers"):
        # ``auto`` always resolves to transformers – it is the only backend
        # actually implemented in this repo. (No LAVIS fallback: that module
        # does not exist here.)
        from .transformers_blip2 import TransformersBLIP2Reranker

        return TransformersBLIP2Reranker(
            model_name=model_name,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            mode=mode,
        )
    elif backend == "qwen2vl":
        from .qwen2vl_reranker import Qwen2VLCIRReranker

        return Qwen2VLCIRReranker(
            model_name=sub.get("model", cfg.get("rerank_model", "Qwen/Qwen2-VL-2B-Instruct")),
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            min_image_tokens=int(sub.get("min_image_tokens", 64)),
            max_image_tokens=int(sub.get("max_image_tokens", 160)),
            load_in_4bit=bool(sub.get("load_in_4bit", False)),
            lora_checkpoint=sub.get("lora_checkpoint"),
        )
    elif backend == "lavis":
        raise NotImplementedError(
            "rerank_backend: lavis is not implemented in this repo "
            "(aicsearch.rerank.lavis_blip2 does not exist). "
            "Use rerank_backend: transformers (or auto)."
        )
    else:
        raise ValueError(f"Unsupported rerank_backend: {backend}")
