# Source: https://huggingface.co/visheratin/mexma-siglip2/blob/main/mexma_siglip.py
# Commit: 0f9c76950b80e4d36a6c89cff8f0100300e71039
# License: MIT (c) visheratin
# Vendored verbatim into this repo so queryyy never has to pass
# trust_remote_code=True when loading this model.
# Changes from upstream:
# 1. The two sub-configs are read from local JSON files (mexma_text_config.json,
#    mexma_vision_config.json in this same folder) instead of being re-fetched
#    from the hub on every __init__.
# 2. `SiglipVisionModel(vision_congig).vision_model` -> read that attribute
#    dynamically instead of assuming it exists. Upstream was written against
#    transformers==4.46.3, where SiglipVisionModel wraps an inner
#    `.vision_model` submodule holding embeddings/encoder/post_layernorm/head.
#    Some later transformers releases flattened SiglipVisionModel to hold
#    those submodules directly, dropping the `.vision_model` attribute; other
#    releases still wrap it the original way. Both shapes have been seen in
#    the wild across the environments this repo runs in, so this file checks
#    for the attribute instead of assuming either shape -- see
#    `_unwrap_vision_model` below. Either way the checkpoint's state_dict key
#    names are unaffected: the submodule names (embeddings, encoder,
#    post_layernorm, head) are identical, only the presence of one extra
#    wrapping level differs.
# 3. Added `vision_attn_implementation` to MexmaSigLIPConfig (default "eager",
#    same as upstream when optimized=False). Upstream only offers eager
#    attention unless optimized=True, which also switches the vision tower to
#    bfloat16 -- a numeric change that needs its own validation. Setting
#    vision_attn_implementation="sdpa" gets PyTorch's fused attention kernel
#    (no extra dependency, no dtype change) independently of that. Must be
#    measured against "eager" on real images (cosine) before being used for
#    anything that gets written to disk.

from pathlib import Path
from typing import List, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import (
    PretrainedConfig,
    PreTrainedModel,
    SiglipVisionConfig,
    SiglipVisionModel,
    XLMRobertaConfig,
    XLMRobertaModel,
)

# Local config files, not hub ids -- see the header comment above.
_HERE = Path(__file__).resolve().parent
_TEXT_CONFIG_PATH = _HERE / "mexma_text_config.json"
_VISION_CONFIG_PATH = _HERE / "mexma_vision_config.json"


class MexmaSigLIPConfig(PretrainedConfig):
    def __init__(
        self,
        optimized: bool = False,
        vision_attn_implementation: str = "eager",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.optimized = optimized
        self.vision_attn_implementation = vision_attn_implementation


class MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = nn.SiLU()(hidden_states)
        hidden_states = self.fc2(hidden_states)
        return hidden_states

class MultiheadAttentionPoolingHead(nn.Module):
    def __init__(self, hidden_size: int, out_hidden_size: int, num_attention_heads: int, layer_norm_eps: float, intermediate_size: int):
        super().__init__()

        self.probe = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.attention = torch.nn.MultiheadAttention(hidden_size, num_attention_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = MLP(hidden_size, intermediate_size)
        self.projector = nn.Linear(hidden_size, out_hidden_size)

    def forward(self, hidden_state):
        batch_size = hidden_state.shape[0]
        probe = self.probe.repeat(batch_size, 1, 1)

        hidden_state = self.attention(probe, hidden_state, hidden_state)[0]

        residual = hidden_state
        hidden_state = self.layernorm(hidden_state)
        hidden_state = residual + self.mlp(hidden_state)
        hidden_state = self.projector(hidden_state)
        return hidden_state[:, 0]


def _unwrap_vision_model(vm):
    """Some transformers releases wrap SiglipVisionModel's own
    embeddings/encoder/post_layernorm/head one level deeper, under a
    `.vision_model` attribute; others hold them directly. Return whichever
    object actually has the submodules, so the rest of this file does not
    need to know or guess which transformers version it is running under."""
    return getattr(vm, "vision_model", vm)


class MexmaSigLIP(PreTrainedModel):
    config_class = MexmaSigLIPConfig

    def __init__(self, config: MexmaSigLIPConfig):
        super().__init__(config)
        self.config = config
        text_config = XLMRobertaConfig.from_json_file(str(_TEXT_CONFIG_PATH))
        if self.config.optimized:
            text_config._attn_implementation = "sdpa"
        self.text_model = XLMRobertaModel(text_config, add_pooling_layer=False)
        self.text_projector = MultiheadAttentionPoolingHead(1024, 1152, 16, 1e-5, 4304)
        vision_congig = SiglipVisionConfig.from_json_file(
            str(_VISION_CONFIG_PATH)
        )
        if self.config.optimized:
            vision_congig._attn_implementation = "flash_attention_2"
            vision_congig.torch_dtype = "bfloat16"
        else:
            vision_congig._attn_implementation = self.config.vision_attn_implementation
        self.vision_model = _unwrap_vision_model(SiglipVisionModel(vision_congig))
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.logit_bias = torch.nn.Parameter(torch.ones([]) * -10)

    def forward(self, image_inputs, input_ids, attention_mask, normalize=False):
        text_features = self.encode_texts(input_ids, attention_mask, normalize)
        image_features = self.encode_images(image_inputs, normalize)
        return {
            "image_features": image_features,
            "text_features": text_features,
            "logit_scale": self.logit_scale,
            "logit_bias": self.logit_bias,
        }

    def encode_images(
        self,
        pixel_values,
        normalize=False,
    ):
        features = self.vision_model(pixel_values).pooler_output
        return F.normalize(features, dim=-1) if normalize else features

    def encode_texts(
        self,
        input_ids,
        attention_mask,
        normalize=False,
    ):
        features = self.text_model(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        features = self.text_projector(features)
        return F.normalize(features, dim=-1) if normalize else features

    def get_logits(
        self,
        input_ids,
        attention_mask,
        pixel_values,
    ):
        image_features = self.encode_images(pixel_values, normalize=True)
        text_features = self.encode_texts(input_ids, attention_mask, normalize=True)
        image_logits = (
            self.logit_scale.exp() * image_features @ text_features.T + self.logit_bias
        )
        text_logits = image_logits.T
        return image_logits, text_logits
