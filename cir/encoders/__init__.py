"""Multimodal encoders (image & text) ported from MARVIS."""

from .encoder import Encoded, SUPPORTED_LOADERS, TextEncoder

MultimodalEncoder = TextEncoder

__all__ = ["Encoded", "SUPPORTED_LOADERS", "TextEncoder", "MultimodalEncoder"]
