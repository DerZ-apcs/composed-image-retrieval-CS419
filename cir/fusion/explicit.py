"""Explicit zero-shot image-text fusion methods (SLERP, weighted sum)."""

from __future__ import annotations

import numpy as np


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return v.astype(np.float32)
    return (v / norm).astype(np.float32)


def pool_reference_embeddings(ref_vecs: np.ndarray) -> np.ndarray:
    """Pool one or multiple L2-normalised reference image embeddings into [D]."""
    arr = np.asarray(ref_vecs, dtype=np.float32)
    if arr.ndim == 1:
        return _l2_normalize(arr)
    if arr.ndim == 2:
        if arr.shape[0] == 0:
            raise ValueError("ref_vecs must contain at least one embedding")
        return _l2_normalize(arr.mean(axis=0))
    raise ValueError(f"Expected 1-D or 2-D ref_vecs, got shape {arr.shape}")


def weighted_sum(v0: np.ndarray, v1: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """L2-normalised linear combination: alpha * v0 + (1 - alpha) * v1."""
    v0_n = _l2_normalize(np.asarray(v0, dtype=np.float32).reshape(-1))
    v1_n = _l2_normalize(np.asarray(v1, dtype=np.float32).reshape(-1))
    return _l2_normalize(float(alpha) * v0_n + (1.0 - float(alpha)) * v1_n)


def slerp(v0: np.ndarray, v1: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Spherical linear interpolation between two unit vectors.

    ``alpha`` is the weight of ``v0`` (reference image); ``1 - alpha`` is the
    weight of ``v1`` (modification text). Falls back to ``weighted_sum`` when
    the two vectors are nearly collinear.
    """
    v0_n = _l2_normalize(np.asarray(v0, dtype=np.float32).reshape(-1))
    v1_n = _l2_normalize(np.asarray(v1, dtype=np.float32).reshape(-1))
    t = 1.0 - float(alpha)

    dot = float(np.clip(np.dot(v0_n, v1_n), -1.0, 1.0))
    if abs(dot) > 0.9995:
        return weighted_sum(v0_n, v1_n, alpha=alpha)

    theta_0 = float(np.arccos(dot))
    sin_theta_0 = float(np.sin(theta_0))
    theta_t = theta_0 * t
    sin_theta_t = float(np.sin(theta_t))

    s0 = float(np.cos(theta_t)) - dot * sin_theta_t / sin_theta_0
    s1 = sin_theta_t / sin_theta_0
    return _l2_normalize(s0 * v0_n + s1 * v1_n)


def compose_query_embedding(
    ref_vecs: np.ndarray,
    text_vec: np.ndarray,
    method: str = "slerp",
    alpha: float = 0.5,
) -> np.ndarray:
    """Compose pooled reference image(s) and modification text into one query vector."""
    img_vec = pool_reference_embeddings(ref_vecs)
    txt_vec = _l2_normalize(np.asarray(text_vec, dtype=np.float32).reshape(-1))
    if method == "slerp":
        return slerp(img_vec, txt_vec, alpha=alpha)
    if method == "weighted_sum":
        return weighted_sum(img_vec, txt_vec, alpha=alpha)
    raise ValueError(f"Unsupported explicit fusion method: {method!r}")
