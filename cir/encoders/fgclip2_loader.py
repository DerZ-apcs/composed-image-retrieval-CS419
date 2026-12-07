"""Shared weight-loading for FG-CLIP 2 (qihoo360/fg-clip2-*), trust_remote_code=True.

Deliberately NOT under aicsearch/models/: that package's __init__.py states the
repo's actual convention -- "queryyy never has to call trust_remote_code=True
... only the vendored copy does" -- and FG-CLIP 2 has no native transformers
support (model_type=fgclip2, auto_map.AutoModelForCausalLM), so it cannot
honor that convention. This is DECISION (Nydmeu, P8 handoff, 3.1): default to
trust_remote_code=True pinned to a commit SHA, with the model construction
behind this one function so a later switch to vendoring the two remote-code
files (option (b) in that handoff) only changes this file, not encoder.py or
tools/encode_images.py. If that switch happens, THIS is the file that should
then move into aicsearch/models/.

Used by both aicsearch/encoder.py (query side, text tower only after
_drop_vision_tower) and tools/encode_images.py (image side, full model with
the text tower/heads offloaded to CPU via offload_text_towers). Both must
load the exact same checkpoint the exact same way -- the pairing law again,
at the model-weights level.
"""

from __future__ import annotations


def _from_pretrained_with_dtype(auto_cls, hf_id: str, revision: str, dtype,
                                 **kw):
    """transformers v5 renamed torch_dtype= to dtype=; the installed version
    in a given queryyy env is not something this file should assume (see P8
    handoff T0.1) -- try the new name first, fall back to the old one rather
    than branching on a parsed version string."""
    try:
        return auto_cls.from_pretrained(hf_id, revision=revision, dtype=dtype, **kw)
    except TypeError:
        return auto_cls.from_pretrained(hf_id, revision=revision, torch_dtype=dtype, **kw)


def _patch_text_buffers(model) -> None:
    """Fix the transformers>=5 meta-device buffer bug on the FIRST TEXT
    FORWARD (position_ids garbage ints, mask1/mask2 left on the meta
    device -> IndexError). Verified against the real
    Fgclip2TextEmbeddings.__init__ (modeling_fgclip2.py): position_ids is a
    non-persistent buffer re-registered at longtext_len; mask1/mask2 are
    plain (non-buffer) attributes moved to the right device at forward time
    via `.to(inputs_embeds.device)`, so only their VALUES matter here, not
    their device.

    Applied unconditionally (idempotent): on a transformers version where the
    bug does not trigger, this just reassigns the same correct values the
    checkpoint already produced. Do not gate this behind a parsed
    transformers version string -- see _from_pretrained_with_dtype above for
    the same reasoning.
    """
    import torch

    emb = model.text_model.embeddings
    tc = model.config.text_config
    emb.position_ids = torch.arange(tc.longtext_len).expand((1, -1))
    m1 = torch.zeros([tc.longtext_len, 1])
    m1[:tc.keep_len] = 1
    emb.mask1 = m1
    m2 = torch.zeros([tc.longtext_len, 1])
    m2[tc.keep_len:] = 1
    emb.mask2 = m2


def build_fgclip2(hf_id: str, revision: str, dtype: str, *, device: str = "cuda"):
    """Load FG-CLIP 2 with pinned weights, patched text buffers, on `device`.

    dtype is a torch dtype NAME ("float32"/"float16"/"bfloat16"), matching
    how aicsearch/encoder.py and tools/encode_images.py already carry dtype
    around as a string. Weights load directly in this dtype (no autocast
    stacked on top) -- mirrors the openclip --precision path.

    Does NOT use device_map="auto" -- see the P8 handoff spec doc, that is
    what forces meta-device init.
    """
    import torch
    from transformers import AutoModelForCausalLM

    if not revision:
        raise ValueError(
            "fgclip2 requires a pinned hf_revision -- an unpinned load could "
            "silently pick up a different checkpoint than the shards (or the "
            "query encoder) were built with")

    torch_dtype = getattr(torch, dtype)
    model = _from_pretrained_with_dtype(
        AutoModelForCausalLM, hf_id, revision, torch_dtype, trust_remote_code=True)
    _patch_text_buffers(model)
    model = model.to(device, dtype=torch_dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# Attribute names confirmed against the real Fgclip2Model.__init__
# (modeling_fgclip2.py, pinned revision): self.text_model, self.vision_model,
# self.longtext_head, self.boxtext_head, self.dense_feature_head. Do not
# guess these from print(model) at a different revision without re-checking --
# the P8 handoff spec explicitly warns this model's remote code could change
# if the revision were ever left unpinned.
_TEXT_SIDE_ATTRS = ("text_model", "longtext_head", "boxtext_head", "dense_feature_head")


def offload_text_towers(model) -> list[str]:
    """Move the text tower + both projection heads + the (unused, for our
    image-only path) dense-feature head to CPU, freeing ~1.4GB of VRAM for a
    bulk image encode. Changes nothing numerically on the image side --
    get_image_features never touches these. Returns the attribute names
    actually found and moved (so a caller can print/log it rather than
    silently no-op if an attribute name ever drifts).
    """
    moved = []
    for attr in _TEXT_SIDE_ATTRS:
        mod = getattr(model, attr, None)
        if mod is not None:
            mod.to("cpu")
            moved.append(attr)
    return moved


def determine_max_value(width: int, height: int) -> int:
    """Port of the FG-CLIP 2 README's determine_max_value(): the NaFlex
    patch-count bucket for one image, from the training grid
    {128, 256, 576, 784, 1024}. (width, height) in pixels, patch_size=16
    baked in (matches config.json vision_config.patch_size for every
    released FG-CLIP 2 variant).
    """
    n = (int(width) // 16) * (int(height) // 16)
    if n > 784:
        return 1024
    if n > 576:
        return 784
    if n > 256:
        return 576
    if n > 128:
        return 256
    return 128
