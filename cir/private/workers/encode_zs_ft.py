"""Encode ảnh và câu cho hai nhánh zs (backbone gốc) và ft (backbone + LoRA x 0.65).

Theo notebooks/05_private_encode_zs_ft.ipynb (cell 4, 5) và 06_private_v4_paraphrase.ipynb (cell 5C). Ghi vào OUT/<space>/:
  chunks_gallery/chunk_XXX.npy     ảnh
  query_embs_private.npy           câu, mẫu "\\nInstruction: ..."
  query_embs_private_cirprompt.npy câu, đúng mẫu lúc train LoRA (chỉ nhánh ft)
Bị ngắt thì chạy lại là tiếp tục. --check DIR so với embedding gốc.
"""
import argparse, math, os
from pathlib import Path
import numpy as np

MODEL, MAX_PIXELS, CHUNK, ALPHA = "Qwen/Qwen3-VL-Embedding-2B", 160 * 28 * 28, 5000, 0.65
CIR_PROMPT = "Find an image that matches the given reference image and modification instruction."


def load_rgb(path):
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True; Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as im:
            img = im.convert("RGB")
        w, h = img.size
        if w * h > MAX_PIXELS:
            s = math.sqrt(MAX_PIXELS / (w * h)); img = img.resize((max(28, int(w * s) // 28 * 28), max(28, int(h * s) // 28 * 28)), Image.BICUBIC)
        return img
    except Exception:
        return Image.new("RGB", (224, 224))      # ảnh thiếu hoặc hỏng: ảnh đen, như lúc nộp


def message(n_img, text, style):
    img = [{"type": "image"}] * n_img
    if style == "image":
        c = img
    elif style == "plain":
        c = img + [{"type": "text", "text": f"\nInstruction: {text}"}]
    else:
        c = [{"type": "text", "text": f"{CIR_PROMPT}\n"}] + img + [{"type": "text", "text": f"\n{text}"}]
    return [{"role": "user", "content": c}]


def save(path, x):
    tmp = path.with_name(path.stem + ".tmp"); np.save(open(tmp, "wb"), x); os.replace(tmp, path)


def main():
    import pandas as pd, torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True, choices=["zs", "ft"]); ap.add_argument("--data", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--lora", help="thư mục p5_qwen3_v2_multidomain (bắt buộc với ft)")
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--check", help="thư mục embedding gốc (có zs/, ft/)")
    a = ap.parse_args(); assert a.space == "zs" or a.lora, "nhánh ft cần --lora"
    q, g = pd.read_csv(Path(a.data) / "queries.csv"), pd.read_csv(Path(a.data) / "images.csv"); path = lambda x: Path(a.images) / f"{str(x).strip().split(':')[-1]}.jpg"
    out = Path(a.out) / a.space; (out / "chunks_gallery").mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    proc = AutoProcessor.from_pretrained(MODEL); proc.tokenizer.padding_side = "left"
    model = AutoModel.from_pretrained(MODEL, dtype=dtype)
    if a.space == "ft":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.lora); n = 0
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.data.mul_(ALPHA); n += 1
        assert n, "LoRA chưa được nạp"; model = model.merge_and_unload()
    model = model.to("cuda").eval()

    @torch.inference_mode()
    def encode(items, style):
        vec = []
        for s in range(0, len(items), a.bs):
            b = items[s:s + a.bs]; texts = [proc.apply_chat_template(message(len(p), t, style), tokenize=False, add_generation_prompt=False) for p, t in b]
            x = proc(text=texts, images=[load_rgb(f) for p, _ in b for f in p], padding=True, return_tensors="pt").to("cuda")
            with torch.amp.autocast("cuda", dtype=dtype):
                h = model(**x).last_hidden_state
            vec.append(F.normalize(h[:, -1].float(), dim=-1).cpu().numpy().astype(np.float16))   # đệm bên trái nên token cuối là vị trí -1
        return np.concatenate(vec)

    done = []
    refs = [[path(x) for x in (r, s) if x] for r, s in zip(q.reference_image_id.astype(str), q.reference_image_id_2.fillna("").astype(str).str.strip())]
    for f, style in [("query_embs_private.npy", "plain")] + ([("query_embs_private_cirprompt.npy", "train")] if a.space == "ft" else []):
        if not (out / f).exists():
            save(out / f, encode(list(zip(refs, q.instruction.astype(str))), style))
        done.append(f); print("xong", f, flush=True)
    for c in range(math.ceil(len(g) / CHUNK)):
        f = f"chunks_gallery/chunk_{c:03d}.npy"
        if not (out / f).exists():
            save(out / f, encode([([path(x)], "") for x in g.image_id[c * CHUNK:(c + 1) * CHUNK]], "image"))
        done.append(f); print("xong", f, flush=True)
    for f in done if a.check else []:
        old = Path(a.check) / a.space / f
        if old.exists():
            cos = (np.load(old).astype(np.float32) * np.load(out / f).astype(np.float32)).sum(1); print(f"{f}: cosine với bản gốc trung bình {cos.mean():.4f}, thấp nhất {cos.min():.4f}")


if __name__ == "__main__":
    main()
