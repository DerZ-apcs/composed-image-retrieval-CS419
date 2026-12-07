"""Image-text composition and rank fusion modules for CIR."""

from .explicit import compose_query_embedding, pool_reference_embeddings, slerp, weighted_sum
from .rrf import RRF_K, weighted_rrf

__all__ = [
    "RRF_K",
    "compose_query_embedding",
    "pool_reference_embeddings",
    "slerp",
    "weighted_rrf",
    "weighted_sum",
]
