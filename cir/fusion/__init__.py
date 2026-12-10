"""Image-text composition and rank fusion modules for CIR."""

from .combiner import Combiner
from .explicit import compose_query_embedding, pool_reference_embeddings, slerp, weighted_sum
from .rrf import RRF_K, weighted_rrf
from . import score_fusion

__all__ = [
    "Combiner",
    "RRF_K",
    "compose_query_embedding",
    "pool_reference_embeddings",
    "slerp",
    "weighted_rrf",
    "weighted_sum",
]
