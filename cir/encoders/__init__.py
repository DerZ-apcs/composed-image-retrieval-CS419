"""Multimodal encoders (image & text) for Composed Image Retrieval."""

from .encoder import Encoded, SUPPORTED_LOADERS, TextEncoder
from .gme_qwen2vl import GMEQwen2VLEncoder

MultimodalEncoder = TextEncoder

__all__ = [
    "Encoded",
    "GMEQwen2VLEncoder",
    "MultimodalEncoder",
    "SUPPORTED_LOADERS",
    "TextEncoder",
]
