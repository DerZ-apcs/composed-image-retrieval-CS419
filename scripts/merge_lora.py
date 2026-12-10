"""Merge several LoRA adapters (P1 + P2) into ONE full model (Model Soup, +0 parameters).

Why not PEFT ``add_weighted_adapter(combination_type="linear")``: it averages A and B
separately, and (w1*B1 + w2*B2)(w1*A1 + w2*A2) != w1*B1A1 + w2*B2A2 (cross terms).
Here every adapter's exact delta dW_i = scale_i * B_i @ A_i is computed and combined:

  linear : W = W0 + sum_i w_i * dW_i
  ties   : TIES-merging on the dW_i (trim to top-`density` magnitudes, elect sign, disjoint mean),
           then W = W0 + lambda * merged   (lambda = --ties-lambda)

The adapters must share r, lora_alpha and target_modules (Quy tac 1); this is checked.

Example:
    python scripts/merge_lora.py --base-model Alibaba-NLP/gme-Qwen2-VL-2B-Instruct \
        --adapters $CKPT/p1_gme_mb $CKPT/p2_gme_lasco --weights 0.5 0.5 --method linear \
        --out-dir $CKPT/gme_merged_p1_p2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def check_compatible(adapter_dirs: list[Path]) -> dict:
    cfgs = [json.loads((d / "adapter_config.json").read_text(encoding="utf-8")) for d in adapter_dirs]
    keys = ("r", "lora_alpha", "use_rslora")
    ref = cfgs[0]
    for d, c in zip(adapter_dirs[1:], cfgs[1:]):
        for k in keys:
            if c.get(k) != ref.get(k):
                raise ValueError(f"{d}: {k}={c.get(k)} differs from {adapter_dirs[0]}: {ref.get(k)} (Quy tac 1)")
        if set(c.get("target_modules") or []) != set(ref.get("target_modules") or []):
            raise ValueError(f"{d}: target_modules {c.get('target_modules')} != {ref.get('target_modules')}")
        if c.get("base_model_name_or_path") != ref.get("base_model_name_or_path"):
            print(f"WARNING: base_model_name_or_path differs: {c.get('base_model_name_or_path')} vs "
                  f"{ref.get('base_model_name_or_path')}")
    return ref


def ties_merge(deltas: list[torch.Tensor], weights: list[float], density: float) -> torch.Tensor:
    stacked = torch.stack([d.float() * w for d, w in zip(deltas, weights)])  # [n, ...]
    if density < 1.0:
        flat = stacked.reshape(stacked.shape[0], -1)
        k = max(1, int(flat.shape[1] * density))
        thresh = flat.abs().kthvalue(flat.shape[1] - k + 1, dim=1, keepdim=True).values
        flat = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
        stacked = flat.reshape(stacked.shape)
    sign = torch.sign(stacked.sum(dim=0))
    agree = (torch.sign(stacked) == sign) & (stacked != 0)
    num = (stacked * agree).sum(dim=0)
    den = agree.sum(dim=0).clamp_min(1)
    return num / den


def load_base(model_class: str, base: str, dtype: torch.dtype):
    if model_class == "qwen2vl":
        from transformers import Qwen2VLForConditionalGeneration

        return Qwen2VLForConditionalGeneration.from_pretrained(base, torch_dtype=dtype)
    if model_class == "causal_lm":
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
    raise ValueError(model_class)


def merge(base_model: str, adapters: list[Path], weights: list[float], method: str, density: float,
          ties_lambda: float, model_class: str, dtype: torch.dtype, device: str):
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer

    check_compatible(adapters)
    model = load_base(model_class, base_model, dtype).to(device)
    names = [f"a{i}" for i in range(len(adapters))]
    peft_model = PeftModel.from_pretrained(model, str(adapters[0]), adapter_name=names[0])
    for n, a in zip(names[1:], adapters[1:]):
        peft_model.load_adapter(str(a), adapter_name=n)

    n_layers = 0
    with torch.no_grad():
        for _, module in peft_model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            present = [n for n in names if n in module.lora_A]
            if not present:
                continue
            if len(present) != len(names):
                raise RuntimeError("An adapter is missing a module the others have; target_modules differ")
            deltas = [module.get_delta_weight(n).float() for n in names]
            if method == "linear":
                merged = sum(w * d for w, d in zip(weights, deltas))
            else:
                merged = ties_lambda * ties_merge(deltas, weights, density)
            base_w = module.get_base_layer().weight
            base_w.data += merged.to(base_w.dtype)
            n_layers += 1
    merged_model = peft_model.unload()  # drop LoRA modules WITHOUT merging them again
    return merged_model, n_layers


def main() -> None:
    p = argparse.ArgumentParser(description="Merge LoRA adapters (linear / TIES) into one full model.")
    p.add_argument("--base-model", default="Alibaba-NLP/gme-Qwen2-VL-2B-Instruct")
    p.add_argument("--adapters", nargs="+", required=True)
    p.add_argument("--weights", nargs="+", type=float, default=None, help="Default: equal (linear) / 1.0 (ties)")
    p.add_argument("--method", choices=["linear", "ties"], default="linear")
    p.add_argument("--density", type=float, default=0.5, help="TIES: fraction of each delta kept")
    p.add_argument("--ties-lambda", type=float, default=1.0)
    p.add_argument("--model-class", choices=["qwen2vl", "causal_lm"], default="qwen2vl")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    adapters = [Path(a) for a in args.adapters]
    weights = args.weights or ([1.0 / len(adapters)] * len(adapters) if args.method == "linear"
                               else [1.0] * len(adapters))
    if len(weights) != len(adapters):
        raise ValueError("--weights must match --adapters")

    model, n_layers = merge(args.base_model, adapters, weights, args.method, args.density,
                            args.ties_lambda, args.model_class, getattr(torch, args.dtype), args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    try:  # processor/tokenizer so the merged folder can be used as hf_id directly
        if args.model_class == "qwen2vl":
            from transformers import AutoProcessor

            AutoProcessor.from_pretrained(args.base_model).save_pretrained(out)
        else:
            from transformers import AutoTokenizer

            AutoTokenizer.from_pretrained(args.base_model).save_pretrained(out)
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: could not copy processor/tokenizer: {e}")
    n_params = sum(p.numel() for p in model.parameters())
    info = {"base_model": args.base_model, "adapters": [str(a) for a in adapters], "weights": weights,
            "method": args.method, "density": args.density, "ties_lambda": args.ties_lambda,
            "merged_lora_layers": n_layers, "num_parameters": n_params, "dtype": args.dtype}
    (out / "merge_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Merged {n_layers} LoRA layers -> {out} ({n_params / 1e9:.3f}B params)")


if __name__ == "__main__":
    main()
