"""Shared weight-loading for the vendored MexmaSigLIP architecture.

Kept separate from mexma_siglip.py (which is vendored near-verbatim, see its
header) so this file can be normal queryyy code: reviewed, tested, and free
to change without touching the vendored copy.

Used by both aicsearch/encoder.py (query side, text tower only) and
tools/encode_images.py (image side, full model). Both must load the exact
same checkpoint the exact same way, or the two towers end up in different
spaces -- the pairing law applies here too, just at the model-weights level
instead of the row level.
"""

from __future__ import annotations

from .mexma_siglip import MexmaSigLIP, MexmaSigLIPConfig

# The one unexpected key some transformers versions are known to drop as a
# buffer rather than register as a parameter. Filtering it out is a policy
# decision (it widens what counts as "the checkpoint matches"), so it is
# named explicitly here instead of being silently absorbed by strict=False.
_ALLOWED_UNEXPECTED = {"text_model.embeddings.position_ids"}


def build_mexma_siglip(hf_id: str, revision: str, *, optimized: bool = False,
                        vision_attn_implementation: str = "eager"):
    """Construct MexmaSigLIP and load its weights with strict checking.

    Raises RuntimeError with an actionable message on any mismatch instead of
    silently degrading to strict=False: a checkpoint that does not match the
    vendored architecture should fail loudly, not produce vectors quietly.

    vision_attn_implementation only takes effect when optimized=False (when
    optimized=True the vision tower always uses flash_attention_2); it does
    not change what is in the checkpoint, only how attention is computed, so
    it never affects strict-loading.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    model = MexmaSigLIP(MexmaSigLIPConfig(
        optimized=optimized, vision_attn_implementation=vision_attn_implementation))
    weights_path = hf_hub_download(hf_id, "model.safetensors", revision=revision)
    state_dict = load_file(weights_path)

    try:
        model.load_state_dict(state_dict, strict=True)
        return model
    except RuntimeError:
        pass  # fall through to the diagnostic strict=False pass below

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    bad_unexpected = [k for k in unexpected if k not in _ALLOWED_UNEXPECTED]
    if missing or bad_unexpected:
        raise RuntimeError(
            "mexma_siglip2 checkpoint does not match the vendored architecture "
            f"(hf_id={hf_id!r} revision={revision!r}).\n"
            f"missing keys: {list(missing)}\n"
            f"unexpected keys: {bad_unexpected}\n"
            "This must be understood and fixed deliberately -- do not widen "
            "_ALLOWED_UNEXPECTED or switch to strict=False to make the error "
            "go away.")
    return model
