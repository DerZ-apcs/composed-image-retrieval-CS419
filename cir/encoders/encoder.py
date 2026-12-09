"""Encode text and image queries into the indexed keyframe vector space.

The configured model is loaded lazily and shared by both query modalities. The
runtime image transform is fingerprinted so image search can refuse a processor
that differs from the one used to build the offline shards.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json

import numpy as np

SUPPORTED_LOADERS = ("openclip", "hf_clip", "bge_vl", "mexma_siglip2", "siglip2_naflex", "fgclip2")


@contextmanager
def _nan_init():
    """Replace torch's random-init functions with NaN fills while a model is
    being constructed.

    `create_model_from_pretrained` builds the architecture with random weights
    and then immediately overwrites them from the checkpoint, so the random
    init is pure waste (~3-5s for this model). But naively disabling init is
    dangerous: if the checkpoint doesn't cover every parameter, the model
    would silently keep garbage values and still "work", just producing wrong
    vectors. Filling with NaN instead turns that failure mode loud -- see
    `_assert_finite`, called right after the checkpoint loads.

    Only the random-init functions are patched. `constant_`/`zeros_`/`ones_`
    are left alone: bias and buffer tensors legitimately use those and may be
    intentionally absent from the checkpoint.
    """
    import torch
    import torch.nn.init as init

    def _nan_fill(t, *a, **k):
        # Real nn.init functions run under torch.no_grad() internally (they
        # in-place-write a leaf parameter that requires_grad -- without
        # no_grad(), autograd refuses that op). Match that here.
        with torch.no_grad():
            return t.fill_(float("nan"))

    names = ("normal_", "trunc_normal_", "uniform_", "xavier_uniform_",
             "xavier_normal_", "kaiming_uniform_", "kaiming_normal_")
    saved = {n: getattr(init, n) for n in names if hasattr(init, n)}
    for n in saved:
        setattr(init, n, _nan_fill)
    try:
        yield
    finally:
        for n, fn in saved.items():
            setattr(init, n, fn)


def _assert_finite(model, hf_id: str) -> None:
    """Raise loudly if any parameter wasn't covered by the checkpoint load.

    Paired with `_nan_init`: parameters the checkpoint didn't touch are still
    NaN at this point. A silent pass here would mean the model "works" but
    produces vectors outside the space the offline shards were built in --
    the worst failure mode this repo has, since nothing downstream can detect
    it. Do not work around this by re-enabling random init; it means the
    architecture and checkpoint have drifted apart and that needs fixing, not
    hiding.
    """
    import torch

    bad = [name for name, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        raise RuntimeError(
            f"{hf_id}: {len(bad)} parameter(s) not covered by the checkpoint: "
            f"{bad[:5]}. Do not silence this by turning random-init back on -- "
            "it means the architecture and checkpoint have drifted apart.")


@dataclass
class Encoded:
    """Query vectors and any warnings raised while encoding."""
    vecs: np.ndarray                       # [B, D] float32, L2-normalised
    n_tokens: list[int | None] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _pick_dtype(device: str, requested: str | None) -> str:
    """fp16 on CUDA, fp32 on CPU."""
    if requested:
        return requested
    return "float16" if str(device).startswith("cuda") else "float32"


class TextEncoder:
    """Lazy multimodal query encoder. Call :meth:`load` before encoding."""

    def __init__(self, hf_id: str, loader: str, dim: int,
                 context_length: int = 64, device: str = "cpu",
                 dtype: str | None = None, revision: str | None = None,
                 normalized: bool = True,
                 preprocess_fingerprint: str | None = None,
                 data_root: str | Path | None = None,
                 model_key: str | None = None,
                 walk_type: str | None = None):
        if loader not in SUPPORTED_LOADERS:
            raise ValueError(f"unsupported loader {loader!r} -- update queryyy "
                             f"(known: {', '.join(SUPPORTED_LOADERS)})")
        self.hf_id = hf_id
        self.loader = loader
        self.dim = int(dim)
        self.context_length = int(context_length or 64)
        self.device = device
        self.dtype = _pick_dtype(device, dtype)
        self.revision = revision
        self.normalized = bool(normalized)
        # fgclip2 only: "short" | "box" | "long" -- selects the projection
        # head (see aicsearch/fgclip2_loader.py / P8 handoff 3.2). Ignored by
        # every other loader. One walk_type per ranked list -- never fuse or
        # threshold across heads, they are not score-calibrated against each
        # other.
        self.walk_type = walk_type or "short"
        self.expected_preprocess_fingerprint = preprocess_fingerprint
        self.runtime_preprocess_fingerprint: str | None = None
        # Local fp16 weight cache (openclip loader only) -- see _fp16_cache_paths.
        # None unless the caller (from_catalog) supplies both.
        self.data_root = data_root
        self.model_key = model_key
        self.model = None
        self.tokenizer = None
        self.preprocess = None
        self.warnings: list[str] = []

    @classmethod
    def from_index_json(cls, index_json: dict, device: str = "cpu",
                        dtype: str | None = None,
                        data_root: str | Path | None = None,
                        model_key: str | None = None) -> "TextEncoder":
        return cls(hf_id=index_json["hf_id"], loader=index_json["loader"],
                   dim=int(index_json["dim"]),
                   context_length=int(index_json.get("text_context_length") or 64),
                   device=device, dtype=dtype,
                   revision=index_json.get("hf_revision"),
                   normalized=bool(index_json.get("normalized", True)),
                   preprocess_fingerprint=index_json.get("preprocess_fingerprint"),
                   data_root=data_root, model_key=model_key,
                   walk_type=index_json.get("walk_type"))

    @classmethod
    def from_catalog(cls, cat, device: str = "cpu",
                     dtype: str | None = None) -> "TextEncoder":
        return cls.from_index_json(cat.index_json, device=device, dtype=dtype,
                                   data_root=getattr(cat, "data_root", None),
                                   model_key=getattr(cat, "model_key", None))

    # ------------------------------------------------------------------- load
    def load(self) -> "TextEncoder":
        if self.model is not None:
            return self
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise ImportError(
                'torch is missing. Install the query extra:\n'
                '  pip install -e ".[query]"\n'
                "On a CPU-only Linux box install torch first:\n"
                "  pip install torch --index-url "
                "https://download.pytorch.org/whl/cpu") from e

        if str(self.device).startswith("cuda") and not torch.cuda.is_available():
            self.warnings = [f"device={self.device} was asked for but this torch "
                             "has no CUDA; falling back to cpu"]
            self.device = "cpu"
            self.dtype = _pick_dtype(self.device, None)

        if self.loader == "openclip":
            self._load_openclip()
        elif self.loader == "mexma_siglip2":
            self._load_mexma()
        elif self.loader == "fgclip2":
            self._load_fgclip2()
        elif self.loader == "bge_vl":
            self._load_bge_vl()
        else:
            self._load_hf_clip()

        probe = self._forward(["kiem tra"])
        got = int(probe.shape[-1])
        if got != self.dim:
            raise RuntimeError(
                f"{self.hf_id} produces {got}-d text vectors but index.json says "
                f"dim={self.dim}. These vectors are not in the same space as the "
                "shards; refusing to search.")
        return self

    def _load_openclip(self) -> None:
        import torch
        try:
            import open_clip
        except ImportError as e:
            raise ImportError('open_clip is missing: pip install -e ".[query]"') from e

        name = self.hf_id if self.hf_id.startswith("hf-hub:") else f"hf-hub:{self.hf_id}"
        cache_paths = self._fp16_cache_paths()
        model = preprocess = None

        if cache_paths is not None:
            weights_path, sidecar_path = cache_paths
            if self._fp16_cache_matches(sidecar_path):
                try:
                    model, preprocess = self._load_openclip_from_fp16_cache(
                        open_clip, name, weights_path)
                    _assert_finite(model, self.hf_id)
                except Exception as e:                   # noqa: BLE001
                    # Any problem with the local cache (corrupt file, key
                    # mismatch, unexpected open_clip API) falls back to the
                    # normal, always-correct load below. Never let a bad
                    # cache produce a model we didn't fully verify.
                    self.warnings.append(
                        f"fp16 cache at {weights_path} could not be used "
                        f"({type(e).__name__}: {e}); loading full checkpoint instead")
                    model = preprocess = None

        if model is None:
            try:
                with _nan_init():
                    model, preprocess = open_clip.create_model_from_pretrained(name)
            except ModuleNotFoundError as e:
                raise ImportError(
                    f"{e.name} is missing, which this model's tokenizer needs: "
                    'pip install -e ".[query]"') from e
            _assert_finite(model, self.hf_id)
            if cache_paths is not None:
                try:
                    self._save_fp16_cache(model, *cache_paths)
                except Exception as e:                    # noqa: BLE001
                    self.warnings.append(
                        f"could not write fp16 cache at {cache_paths[0]}: "
                        f"{type(e).__name__}: {e}")

        try:
            self.tokenizer = open_clip.get_tokenizer(name)
        except ModuleNotFoundError as e:
            raise ImportError(
                f"{e.name} is missing, which this model's tokenizer needs: "
                'pip install -e ".[query]"') from e
        except OSError as e:
            # NOT a weights problem -- the fp16 cache above only ever caches
            # weights. open_clip.get_tokenizer() on a "hf-hub:timm/*" name
            # goes through transformers.AutoTokenizer, which needs
            # tokenizer.json / special_tokens_map.json in the local HF cache.
            # If this model was only ever used for its image tower before
            # (e.g. tools/encode_images.py never touches the tokenizer), that
            # file was never downloaded, and a fully offline run trips this
            # OSError with no mention of "tokenizer" anywhere in the message.
            raise OSError(
                f"Could not load the tokenizer for {name!r} ({type(e).__name__}: {e}).\n"
                "This is very likely a MISSING TOKENIZER FILE in the local "
                "Hugging Face cache, not missing model weights -- the fp16 "
                "cache above only ever caches weights, never the tokenizer.\n"
                "Fix (one time, needs network):\n"
                "  set HF_HUB_OFFLINE=\n"
                "  python -c \"import open_clip; "
                f"open_clip.get_tokenizer({name!r})\"\n"
                "If huggingface.co is blocked, also try:\n"
                "  set HF_ENDPOINT=https://hf-mirror.com") from e

        self.preprocess = preprocess
        self.runtime_preprocess_fingerprint = _repr_fingerprint(preprocess)
        self.model = model.to(self.device, dtype=getattr(torch, self.dtype)).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ---------------------------------------------------------- fp16 cache
    def _fp16_cache_paths(self) -> tuple[Path, Path] | None:
        """`<data_root>/cache/<model_key>.fp16.{safetensors,json}`, or None.

        Only enabled when the caller supplied both `data_root` and
        `model_key` (i.e. via `from_catalog`) -- direct `TextEncoder(...)`
        callers such as tests get the plain, uncached path.
        """
        if self.loader != "openclip" or not self.data_root or not self.model_key:
            return None
        cache_dir = Path(self.data_root) / "cache"
        return (cache_dir / f"{self.model_key}.fp16.safetensors",
                cache_dir / f"{self.model_key}.fp16.json")

    def _fp16_cache_sidecar_fields(self) -> dict:
        """Everything that must match for the cache to be valid for this
        encoder. If any of these drift (model swapped, dim changed, revision
        pinned/unpinned), the cache must be ignored rather than silently
        loaded into the wrong architecture -- a vector-space mismatch is the
        worst failure mode this repo can have."""
        return {"hf_id": self.hf_id, "dim": self.dim, "loader": self.loader,
                "revision": self.revision}

    def _fp16_cache_matches(self, sidecar_path: Path) -> bool:
        try:
            saved = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return saved == self._fp16_cache_sidecar_fields()

    def _load_openclip_from_fp16_cache(self, open_clip, name: str,
                                       weights_path: Path):
        """Build the architecture on the meta device (no allocation, no
        random-init cost -- `create_model(..., load_weights=False)` skips
        open_clip's own checkpoint load entirely) and assign our cached fp16
        weights straight into it.

        Safe by construction: `load_state_dict(strict=True)` requires every
        key to match exactly, so a stale/incompatible cache raises instead
        of silently producing a differently-shaped or partially-loaded
        model. `preprocess` is rebuilt from `model.visual.preprocess_cfg`,
        which open_clip sets at construction time from the same hub config
        used by `create_model_from_pretrained` -- it does not depend on
        which weights (if any) were loaded.
        """
        import torch
        from safetensors.torch import load_file
        from open_clip.transform import PreprocessCfg, image_transform_v2

        with torch.device("meta"):
            model = open_clip.create_model(name, load_weights=False, device="meta")
        preprocess = image_transform_v2(
            PreprocessCfg(**model.visual.preprocess_cfg), is_train=False)
        state_dict = load_file(str(weights_path))
        model.load_state_dict(state_dict, strict=True, assign=True)

        # `strict=True` only guarantees state_dict's keys matched exactly --
        # it says nothing about buffers that were never in state_dict to
        # begin with (e.g. non-persistent buffers). Those were constructed
        # under `torch.device("meta")` above and would otherwise stay meta
        # (no real storage, uninitialized-looking values on materialization)
        # without ever raising. Check explicitly and fail loud instead.
        still_meta = [n for n, t in
                     list(model.named_parameters()) + list(model.named_buffers())
                     if t.is_meta]
        if still_meta:
            raise RuntimeError(
                f"{len(still_meta)} tensor(s) still on the meta device after "
                f"loading the fp16 cache (not covered by state_dict): "
                f"{still_meta[:5]}")
        return model, preprocess

    def _save_fp16_cache(self, model, weights_path: Path, sidecar_path: Path) -> None:
        """Persist the already-loaded, already-verified model as fp16, plus
        a sidecar recording exactly what it is. Written to temp files and
        renamed into place so a crash mid-write can never leave a partial
        cache that `_fp16_cache_matches` would accept."""
        import torch
        from safetensors.torch import save_file

        weights_path.parent.mkdir(parents=True, exist_ok=True)
        state_dict = {}
        for k, v in model.state_dict().items():
            v = v.detach().to("cpu")
            # Only float/complex tensors are safe to halve -- integer or
            # bool buffers (e.g. position ids) would silently become
            # garbage if cast to float16.
            if v.is_floating_point() or v.is_complex():
                v = v.to(torch.float16)
            state_dict[k] = v.contiguous()
        tmp_weights = weights_path.with_name(weights_path.name + ".tmp")
        save_file(state_dict, str(tmp_weights))
        tmp_weights.replace(weights_path)

        tmp_sidecar = sidecar_path.with_name(sidecar_path.name + ".tmp")
        tmp_sidecar.write_text(
            json.dumps(self._fp16_cache_sidecar_fields()), encoding="utf-8")
        tmp_sidecar.replace(sidecar_path)

    def _load_mexma(self) -> None:
        """MEXMA-SigLIP2 -- vendored architecture, no trust_remote_code.

        Weights come from the hub (data, not code, so no execution risk);
        the architecture comes from aicsearch/models/mexma_siglip.py,
        vendored verbatim under MIT so no custom code from the hub runs on
        anyone's machine.
        """
        import torch
        try:
            from transformers import AutoImageProcessor, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                'transformers is missing: pip install -e ".[query]"') from e
        try:
            from .models.mexma_loader import build_mexma_siglip
        except ImportError as e:
            raise ImportError(
                'huggingface_hub / safetensors are missing: '
                'pip install -e ".[query]"') from e

        if not self.revision:
            raise ValueError(
                "mexma_siglip2 requires hf_revision in index.json -- weights "
                "are not pinned by the vendored code the way the architecture "
                "is, so an unpinned load could silently pick up a different "
                "checkpoint than the one the shards were built with.")

        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_id, revision=self.revision)
        self.preprocess = AutoImageProcessor.from_pretrained(
            self.hf_id, revision=self.revision, use_fast=True)
        self.runtime_preprocess_fingerprint = _processor_fingerprint(self.preprocess)
        model = build_mexma_siglip(self.hf_id, self.revision, optimized=False)
        self.model = model.to(self.device, dtype=getattr(torch, self.dtype)).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _load_fgclip2(self) -> None:
        """FG-CLIP 2 -- trust_remote_code=True, pinned to hf_revision (P8
        handoff DECISION 3.1a). Shared loader with tools/encode_images.py:
        same model id/revision/dtype, so the query-side text tower is
        byte-identical to the one the shards were built with (pairing law,
        at the weights level). The vision tower is dropped after load --
        _drop_vision_tower already covers this loader's "vision_model"
        attribute, no changes needed there.
        """
        try:
            from transformers import AutoTokenizer
        except ImportError as e:
            raise ImportError(
                'transformers is missing: pip install -e ".[query]"') from e
        try:
            from .fgclip2_loader import build_fgclip2
        except ImportError as e:
            raise ImportError(
                'huggingface_hub / safetensors are missing: '
                'pip install -e ".[query]"') from e

        if not self.revision:
            raise ValueError(
                "fgclip2 requires hf_revision in index.json -- an unpinned "
                "load could silently pick up a different checkpoint than "
                "the shards were built with")

        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_id, revision=self.revision)
        model = build_fgclip2(self.hf_id, self.revision, self.dtype, device=self.device)
        _drop_vision_tower(model)
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _load_bge_vl(self) -> None:
        """Load BAAI/BGE-VL-{base,large} (CLIP architecture trained on MegaPairs)."""
        import torch
        from transformers import CLIPModel, CLIPProcessor

        proc_id = self.hf_id
        # Allow loading fine-tuned local checkpoint dir that reuses base processor
        processor = CLIPProcessor.from_pretrained(proc_id, revision=self.revision)
        model = CLIPModel.from_pretrained(self.hf_id, revision=self.revision)
        self.preprocess = processor.image_processor
        self.tokenizer = processor.tokenizer
        self.runtime_preprocess_fingerprint = _processor_fingerprint(self.preprocess)
        self.model = model.to(self.device, dtype=getattr(torch, self.dtype)).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _load_hf_clip(self) -> None:
        import torch
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                'transformers is missing: pip install -e ".[query]"') from e

        if self.loader == "siglip2_naflex" and not self.revision:
            raise ValueError(
                "siglip2_naflex requires hf_revision in index.json -- an unpinned "
                "load could pick up a different checkpoint than the shards were "
                "built with")

        # revision=None here is the pre-existing default for clip_vitb32_aic25b1,
        # so that loader's behavior is unchanged. Historical hf_clip indexes do
        # not have a verified preprocessing fingerprint either way -- image
        # search's compatibility gate rejects them before inference.
        model = AutoModel.from_pretrained(self.hf_id, revision=self.revision)
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_id, revision=self.revision)
        _drop_vision_tower(model)
        self.model = model.to(self.device, dtype=getattr(torch, self.dtype)).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ---------------------------------------------------------------- encode
    def encode(self, texts: str | list[str]) -> Encoded:
        if isinstance(texts, str):
            texts = [texts]
        if self.model is None:
            self.load()

        counts = [self._count_tokens(t) for t in texts]
        warnings = list(self.warnings) + [
            f"Query truncated: {n} tokens > {self.context_length}"
            for t, n in zip(texts, counts)
            if n is not None and n > self.context_length
        ]

        feats = self._forward(texts)
        vecs = feats.float()
        vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return Encoded(vecs=vecs.cpu().numpy().astype(np.float32),
                       n_tokens=counts, warnings=warnings)

    def encode_raw(self, texts: str | list[str]) -> np.ndarray:
        """Return un-normalised float32 text projection vectors [B, D]."""
        if isinstance(texts, str):
            texts = [texts]
        if self.model is None:
            self.load()
        feats = self._forward(texts).float()
        return feats.cpu().numpy().astype(np.float32)

    def encode_one(self, text: str) -> Encoded:
        enc = self.encode([text])
        return enc

    def encode_image(self, image) -> Encoded:
        """Encode one decoded RGB PIL image with the offline image transform."""
        if self.model is None:
            self.load()
        self._validate_image_preprocess()

        feats = self._forward_image(image)
        vecs = feats.float()
        if self.normalized:
            vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        got = int(vecs.shape[-1])
        if got != self.dim:
            raise RuntimeError(
                f"{self.hf_id} produces {got}-d image vectors but the active "
                f"index requires {self.dim}; refusing to search.")
        return Encoded(
            vecs=vecs.cpu().numpy().astype(np.float32),
            warnings=list(self.warnings),
        )

    def encode_images(self, images: list) -> Encoded:
        """Encode a batch of RGB PIL images into [B, D] vectors."""
        if not images:
            return Encoded(vecs=np.empty((0, self.dim), dtype=np.float32), warnings=list(self.warnings))
        if self.model is None:
            self.load()
        self._validate_image_preprocess()

        import torch

        with torch.inference_mode():
            if self.loader == "openclip":
                pixels = torch.stack([self.preprocess(img) for img in images])
                pixels = pixels.to(self.device, dtype=getattr(torch, self.dtype))
                out = self.model.encode_image(pixels)
            elif self.loader == "mexma_siglip2":
                pixels = self.preprocess(images=images, return_tensors="pt")["pixel_values"]
                pixels = pixels.to(self.device, dtype=getattr(torch, self.dtype))
                out = self.model.encode_images(pixels, normalize=False)
            elif self.loader == "bge_vl":
                pixels = self.preprocess(images=images, return_tensors="pt")["pixel_values"]
                pixels = pixels.to(self.device, dtype=getattr(torch, self.dtype))
                out = self.model.get_image_features(pixel_values=pixels)
            else:
                raise RuntimeError(f"loader {self.loader!r} has no verified image-query path")
        feats = _unwrap(out, feature_kind="image")
        vecs = feats.float()
        norms = vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if self.normalized:
            vecs = vecs / norms
        enc = Encoded(vecs=vecs.cpu().numpy().astype(np.float32), warnings=list(self.warnings))
        enc.raw_norms = norms.squeeze(-1).cpu().numpy().astype(np.float32)  # type: ignore[attr-defined]
        return enc

    def encode_image_one(self, image) -> Encoded:
        return self.encode_image(image)

    def _forward(self, texts: list[str]):
        import torch

        with torch.inference_mode():
            if self.loader == "openclip":
                toks = self.tokenizer(texts, context_length=self.context_length) \
                    if _accepts_context_length(self.tokenizer) else self.tokenizer(texts)
                if isinstance(toks, dict):
                    toks = {k: v.to(self.device) for k, v in toks.items()}
                    out = self.model.encode_text(**toks)
                else:
                    out = self.model.encode_text(toks.to(self.device))
            elif self.loader == "mexma_siglip2":
                inputs = self.tokenizer(texts, padding="max_length",
                                        max_length=self.context_length,
                                        truncation=True, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self.model.encode_texts(inputs["input_ids"],
                                              inputs["attention_mask"],
                                              normalize=False)
            elif self.loader == "fgclip2":
                # Reference implementation lowercases -- mandatory, not
                # cosmetic (P8 handoff spec doc S6). max_length must match
                # walk_type (64 short/box, 196 long); the model has no
                # assertion for this, a mismatch fails silently with wrong
                # embeddings -- that is exactly what index.json's
                # text_context_length + write_index.py's --walk-type
                # pairing is for. Do not fuse/threshold walk_type="short"
                # and "long" scores against each other -- different
                # projection heads, not score-calibrated.
                texts_lower = [t.lower() for t in texts]
                inputs = self.tokenizer(texts_lower, padding="max_length",
                                        max_length=self.context_length,
                                        truncation=True, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self.model.get_text_features(**inputs, walk_type=self.walk_type)
            else:
                inputs = self.tokenizer(texts, padding="max_length",
                                        max_length=self.context_length,
                                        truncation=True, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self.model.get_text_features(**inputs)
        return _unwrap(out)

    def _forward_image(self, image):
        import torch

        with torch.inference_mode():
            if self.loader == "openclip":
                pixels = self.preprocess(image).unsqueeze(0)
                pixels = pixels.to(
                    self.device, dtype=getattr(torch, self.dtype))
                out = self.model.encode_image(pixels)
            elif self.loader == "mexma_siglip2":
                pixels = self.preprocess(
                    images=image, return_tensors="pt")["pixel_values"]
                pixels = pixels.to(
                    self.device, dtype=getattr(torch, self.dtype))
                out = self.model.encode_images(pixels, normalize=False)
            elif self.loader == "bge_vl":
                pixels = self.preprocess(
                    images=image, return_tensors="pt")["pixel_values"]
                pixels = pixels.to(
                    self.device, dtype=getattr(torch, self.dtype))
                out = self.model.get_image_features(pixel_values=pixels)
            else:
                raise RuntimeError(
                    f"loader {self.loader!r} has no verified image-query path")
        return _unwrap(out, feature_kind="image")

    def _validate_image_preprocess(self) -> None:
        expected = self.expected_preprocess_fingerprint
        actual = self.runtime_preprocess_fingerprint
        if expected is None:
            return
        if not expected or expected == "unverified":
            raise RuntimeError(
                "the active index has no verified preprocessing fingerprint; "
                "image search is disabled")
        if self.preprocess is None or actual is None:
            raise RuntimeError(
                f"loader {self.loader!r} does not expose an image processor")
        if actual != expected:
            raise RuntimeError(
                "runtime image preprocessing does not match the active index "
                f"({actual} != {expected}); image search is disabled")

    # ------------------------------------------------------------ truncation
    def _count_tokens(self, text: str) -> int | None:
        """True token count before truncation, or None if the tokenizer hides it."""
        raw = getattr(self.tokenizer, "tokenizer", self.tokenizer)  # open_clip wraps HF
        for call in (
            lambda: len(raw(text, truncation=False)["input_ids"]),
            lambda: len(raw.encode(text)),
        ):
            try:
                return int(call())
            except Exception:  # noqa: BLE001 -- any failure just means "unknown"
                continue
        return None


# ------------------------------------------------------------------- helpers
_VISION_ATTRS = ("visual", "vision_model", "vision_tower", "visual_projection")


def _drop_vision_tower(model) -> list[str]:
    """Delete the vision tower in place."""
    dropped = []
    for attr in _VISION_ATTRS:
        if getattr(model, attr, None) is not None:
            try:
                delattr(model, attr)
                dropped.append(attr)
            except Exception:  # noqa: BLE001 -- some wrappers refuse; not fatal
                pass
    return dropped


def _accepts_context_length(tokenizer) -> bool:
    import inspect
    try:
        return "context_length" in inspect.signature(tokenizer.__call__).parameters
    except (TypeError, ValueError):
        return False


def _unwrap(out, *, feature_kind: str = "text"):
    """Get the projected feature tensor out of whatever the model returned."""
    import torch

    if isinstance(out, torch.Tensor):
        t = out
    else:
        t = None
        for name in ("pooler_output", "text_embeds", "embeds"):
            cand = getattr(out, name, None)
            if isinstance(cand, torch.Tensor):
                t = cand
                break
        if t is None and isinstance(out, (tuple, list)) and out \
                and isinstance(out[0], torch.Tensor):
            t = out[0]
        if t is None:
            fields = [f for f in dir(out) if not f.startswith("_")]
            raise RuntimeError(
                f"could not find a feature tensor on {type(out).__name__}; "
                f"fields are {fields}. If only 'last_hidden_state' is available "
                "the projection has not been applied -- do not use it, the "
                "vectors would be in a different space from the shards.")
    if t.ndim != 2:
        raise RuntimeError(
            f"{feature_kind} features have shape {tuple(t.shape)}, expected "
            "(batch, dim). "
            "A per-token tensor such as last_hidden_state was probably picked up "
            "instead of the pooled vector.")
    return t


def _repr_fingerprint(preprocess) -> str:
    digest = hashlib.sha256(repr(preprocess).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _processor_fingerprint(processor) -> str:
    digest = hashlib.sha256(
        json.dumps(processor.to_dict(), sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"sha256:{digest}"
