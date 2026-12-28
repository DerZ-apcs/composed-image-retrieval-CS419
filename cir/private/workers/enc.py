# enc.py — encode Qwen3-VL-Embedding-2B ĐÚNG FORMAT CHÍNH THỨC (system instruction + add_generation_prompt=True, ảnh bội 32)
import argparse, json, os, math, re, numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import AutoModel, AutoProcessor
ImageFile.LOAD_TRUNCATED_IMAGES = True; Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(); ap.add_argument("--items"); ap.add_argument("--out"); ap.add_argument("--shard", type=int)
ap.add_argument("--nshard", type=int); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--max_pixels", type=int, default=128*32*32)
a = ap.parse_args()
GAL = "Represent the user's input."
QRY = "Given a reference image and a modification request, retrieve images that satisfy the request."
TXT = "Given a description of a target image, retrieve images that match it."
QRY2 = "Given two reference images and a request that combines them, retrieve images that satisfy the request."
items = json.load(open(a.items)); idx = [i for i in range(len(items)) if i % a.nshard == a.shard]
def load(p):
    if not p or not os.path.exists(p): return Image.new("RGB", (256, 256))
    try:
        with Image.open(p) as im: img = im.convert("RGB")
        w, h = img.size; s = min(1.0, math.sqrt(a.max_pixels / (w * h)))
        nw, nh = max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)
        return img.resize((nw, nh), Image.BICUBIC) if (nw, nh) != (w, h) else img
    except Exception: return Image.new("RGB", (256, 256))
def clean(t):
    t = re.sub(r"<\s*img\s*1\s*>", "the first image", str(t), flags=re.I)
    return re.sub(r"<\s*img\s*2\s*>", "the second image", t, flags=re.I).strip()
proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-Embedding-2B"); proc.tokenizer.padding_side = "right"
m = AutoModel.from_pretrained("Qwen/Qwen3-VL-Embedding-2B", torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()
D = m.config.text_config.hidden_size if hasattr(m.config, "text_config") else m.config.hidden_size
out = np.load(a.out) if os.path.exists(a.out) else np.full((len(idx), D), np.nan, np.float16)
start = int(np.argmax(np.isnan(out[:, 0]))) if np.isnan(out[:, 0]).any() else len(idx)
print(f"[enc {a.shard}] {len(idx)} mục, bắt đầu từ {start}", flush=True)
for s in range(start, len(idx), a.bs):
    sub = [items[i] for i in idx[s:s + a.bs]]; texts, ims = [], []
    for it in sub:
        imgs = it["imgs"]; c = [{"type": "image"} for _ in imgs]
        if it.get("text"): c.append({"type": "text", "text": clean(it["text"])})
        ins = GAL if not it.get("text") else (TXT if not imgs else (QRY2 if len(imgs) == 2 else QRY))
        conv = [{"role": "system", "content": [{"type": "text", "text": ins}]}, {"role": "user", "content": c}]
        texts.append(proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)); ims += [load(p) for p in imgs]
    inp = proc(text=texts, images=(ims or None), padding=True, return_tensors="pt")
    inp = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inp.items()}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        o = m(**inp); h = o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0]
        mk = inp["attention_mask"]; pos = (torch.arange(mk.shape[1], device=mk.device)[None] * mk.long()).argmax(1)
        v = F.normalize(h[torch.arange(h.shape[0], device=h.device), pos].float(), dim=-1)
    out[s:s + len(sub)] = v.cpu().numpy()
    if (s // a.bs) % 100 == 0 or s + a.bs >= len(idx):
        np.save(a.out + ".tmp.npy", out); os.replace(a.out + ".tmp.npy", a.out)
        print(f"[enc {a.shard}] {s+len(sub)}/{len(idx)} | NaN={int(np.isnan(v.cpu().numpy()).any())}", flush=True)
print(f"[enc {a.shard}] XONG", flush=True)
