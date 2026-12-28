# vlm_worker.py — chấm yes/no từng ảnh ứng viên, 1 shard / GPU. score = logit(yes) - logit(no)
import argparse, os, math, re, time, gc
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
ImageFile.LOAD_TRUNCATED_IMAGES = True; Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
for x in ("model", "delta", "prompt", "top50", "queries", "images", "img_dir", "out"): ap.add_argument("--" + x, default="")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--topk", type=int, default=25)
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--max_pixels", type=int, default=256 * 32 * 32); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--deadline", type=float, default=0)
ap.add_argument("--base", default="Qwen/Qwen3-VL-Embedding-2B"); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; DT = torch.float16 if dev == "cuda" else torch.float32
q_df = pd.read_csv(a.queries); sig = lambda x: str(x).strip().split(":")[-1]; g = [sig(x) for x in pd.read_csv(a.images).image_id]
top = np.load(a.top50).astype(np.int64)[:, :a.topk]; assert len(top) == len(q_df) and top.max() < len(g)
img_map = {os.path.splitext(f)[0]: os.path.join(r, f) for r, _, fs in os.walk(a.img_dir) for f in fs if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))}
miss = np.mean([g[j] not in img_map for j in np.unique(top)]); assert miss < 0.01, f"Thiếu {miss*100:.0f}% ảnh ứng viên trong {a.img_dir}"
S = np.load(a.out) if os.path.exists(a.out) else np.full(top.shape, np.nan, np.float32)
todo = [i for i in range(a.limit or len(q_df)) if i % a.nshard == a.shard and np.isnan(S[i]).any()]
proc = AutoProcessor.from_pretrained(a.model); proc.tokenizer.padding_side = "left"
if a.delta:
    P = torch.load(a.delta, map_location="cpu", weights_only=True); m = AutoModel.from_pretrained(a.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    sd = m.state_dict()
    for k, d in P["delta"].items():
        x = d[1].to(dev).float(); x = x if d[0] == "full" else x @ d[2].to(dev).float()
        sd[k].copy_((sd[k].to(dev).float() + x).to(sd[k].dtype).cpu())
    head = P["head"].detach().clone(); del P, sd
else:
    f = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True); V = proc.tokenizer.get_vocab()
    H = f.get_output_embeddings().weight; head = (H[V["yes"]].float() - H[V["no"]].float()).detach().clone(); m = f.model; del f
m = m.to(dev, dtype=DT).eval(); head = head.to(dev).float(); gc.collect()
def load(p):
    try:
        with Image.open(p) as im: img = im.convert("RGB")
    except Exception: img = Image.new("RGB", (256, 256))
    w, h = img.size; s = min(1.0, math.sqrt(a.max_pixels / (w * h)))
    return img.resize((max(64, round(w * s / 32) * 32), max(64, round(h * s / 32) * 32)), Image.BICUBIC)
cache = {}
def get(s):
    if s not in cache:
        if len(cache) > 2000: cache.clear()
        cache[s] = load(img_map.get(s))
    return cache[s]
def clean(t):
    t = re.sub(r"<\s*img\s*1\s*>", "the first image", str(t), flags=re.I); return re.sub(r"<\s*img\s*2\s*>", "the second image", t, flags=re.I).strip()
T = lambda s: {"type": "text", "text": s}; IM = {"type": "image"}
def msg(cap, n):
    if a.prompt == "official":   # đúng định dạng Qwen3-VL-Reranker
        ins = "Given a reference image and a modification request, retrieve images that satisfy the request." if n == 1 else "Given two reference images and a request that combines them, retrieve images that satisfy the request."
        return [{"role": "system", "content": [T('Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".')]},
                {"role": "user", "content": [T("<Instruct>: " + ins), T("<Query>:")] + [IM] * n + [T(cap), T("\n<Document>:"), IM]}]
    return [{"role": "user", "content": [T("Query image:" if n == 1 else "Query images:")] + [IM] * n + [T("\nCandidate image:"), IM,   # câu hỏi theo paper PinPoint
             T(f"\nGiven the query image and the instruction: {cap}, is the candidate image relevant? Answer with 'yes' or 'no' only.")]}]
def forward(txt, ims):
    inp = proc(text=[txt] * len(ims), images=[x for y in ims for x in y], padding=True, return_tensors="pt", do_resize=False).to(dev)
    with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda" and DT == torch.float16):
        h = m(**inp, use_cache=False).last_hidden_state[:, -1].float()
    return (h @ head).cpu().numpy()
bs, bad, n_pairs, t0 = a.bs, 0, 0, time.time(); print(f"[vlm {a.shard}] {len(todo)} query cần chấm | ảnh {len(img_map):,}", flush=True)
for n, i in enumerate(todo):
    if a.deadline and time.time() > a.deadline:   # sắp hết phiên Kaggle: lưu lại, lần sau chạy tiếp
        np.save(a.out + ".tmp.npy", S); os.replace(a.out + ".tmp.npy", a.out); print(f"[vlm {a.shard}] HẾT GIỜ, đã lưu {n}/{len(todo)}", flush=True); break
    r = q_df.iloc[i]; r2 = r.get("reference_image_id_2"); refs = [get(sig(r.reference_image_id))] + ([get(sig(r2))] if isinstance(r2, str) and r2.strip() else [])
    need = np.where(np.isnan(S[i]))[0]; ims = [refs + [get(g[top[i, k]])] for k in need]
    kw = dict(tokenize=False, add_generation_prompt=True)
    try: txt = proc.apply_chat_template(msg(clean(r.instruction), len(refs)), enable_thinking=False, **kw)
    except TypeError: txt = proc.apply_chat_template(msg(clean(r.instruction), len(refs)), **kw)
    if n == 0 and a.shard == 0: print(txt, flush=True)
    out, p = [], 0
    while p < len(ims):
        try: v = forward(txt, ims[p:p + bs])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); assert bs > 1, "OOM ở bs=1"; bs //= 2; print("OOM -> bs", bs, flush=True); continue
        if not np.isfinite(v).all():
            bad += 1
            if DT == torch.float16: print("NaN ở fp16 -> chuyển sang fp32", flush=True); DT = torch.float32; m = m.float(); bs = max(1, bs // 2); continue
            v = np.zeros_like(v)
        out.append(v); p += len(v)
    S[i, need] = np.concatenate(out); n_pairs += len(need)
    if n % 50 == 49 or n == len(todo) - 1:
        np.save(a.out + ".tmp.npy", S); os.replace(a.out + ".tmp.npy", a.out); el = time.time() - t0
        print(f"[vlm {a.shard}] {n+1}/{len(todo)} | {el/60:.1f} phút | còn ~{el/(n+1)*(len(todo)-n-1)/60:.0f} phút | NaN {bad}", flush=True)
if dev == "cuda": print(f"[bench] pairs={n_pairs} seconds={time.time() - t0:.1f} peak_gb={torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
print(f"[vlm {a.shard}] XONG", flush=True)
