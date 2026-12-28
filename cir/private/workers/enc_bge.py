# enc_bge.py — BGE-VL-large (MegaPairs, CLIP-L ~0.43B). Gallery = norm(img); query = norm(text + img [+ img2])
import argparse, json, os, re, numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import CLIPModel, CLIPProcessor
ImageFile.LOAD_TRUNCATED_IMAGES = True; Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(); ap.add_argument("--items"); ap.add_argument("--out"); ap.add_argument("--shard", type=int); ap.add_argument("--nshard", type=int)
ap.add_argument("--bs", type=int, default=128); a = ap.parse_args()
NAME = "BAAI/BGE-VL-large"
try:
    m = CLIPModel.from_pretrained(NAME, torch_dtype=torch.float16)
except Exception as e:
    print("CLIPModel lỗi, thử trust_remote_code:", e, flush=True)
    from transformers import AutoModel; m = AutoModel.from_pretrained(NAME, trust_remote_code=True, torch_dtype=torch.float16)
m = m.cuda().eval(); proc = CLIPProcessor.from_pretrained(NAME)
items = json.load(open(a.items)); idx = [i for i in range(len(items)) if i % a.nshard == a.shard]
def load(p):
    try:
        with Image.open(p) as im: return im.convert("RGB")
    except Exception: return Image.new("RGB", (224, 224))
def clean(t):
    t = re.sub(r"<\s*img\s*1\s*>", "the first image", str(t), flags=re.I)
    return re.sub(r"<\s*img\s*2\s*>", "the second image", t, flags=re.I).strip()
class DS(torch.utils.data.Dataset):
    def __len__(self): return len(idx)
    def __getitem__(self, k):
        it = items[idx[k]]; ims = [load(p) for p in it["imgs"]] or [Image.new("RGB", (224, 224))]
        pv = proc(images=ims, return_tensors="pt")["pixel_values"]
        if pv.shape[0] == 1: pv = torch.cat([pv, torch.zeros_like(pv)])
        return pv[:2], len(it["imgs"]), clean(it.get("text", ""))
def coll(b): return torch.stack([x[0] for x in b]), torch.tensor([x[1] for x in b]), [x[2] for x in b]
dl = torch.utils.data.DataLoader(DS(), batch_size=a.bs, num_workers=4, collate_fn=coll)
# Tự chiếu đặc trưng (không phụ thuộc phiên bản transformers: bản mới trả về object thay vì tensor)
def _pool(o): return o.pooler_output if hasattr(o, "pooler_output") else o[1]
def img_feat(pv): return m.visual_projection(_pool(m.vision_model(pixel_values=pv)))
def txt_feat(ids, am): return m.text_projection(_pool(m.text_model(input_ids=ids, attention_mask=am)))
out = np.zeros((len(idx), m.config.projection_dim), np.float16); p = 0
with torch.inference_mode():
    for pv, nim, txt in dl:
        two = nim == 2; B = pv.shape[0]; pv = pv.cuda().half()
        f1 = img_feat(pv[:, 0]); f1 = f1 * (nim > 0).cuda()[:, None].to(f1.dtype); f = f1   # mục chỉ có chữ thì không cộng ảnh trống
        if two.any():
            f2 = img_feat(pv[:, 1]); f = f1 + two.cuda()[:, None].to(f1.dtype) * f2
        if any(txt):
            t = proc(text=[x or "." for x in txt], return_tensors="pt", padding=True, truncation=True, max_length=77)
            ft = txt_feat(t["input_ids"].cuda(), t["attention_mask"].cuda())
            has = torch.tensor([bool(x) for x in txt], device=f.device)[:, None].to(f.dtype); f = f + has * ft
        out[p:p + B] = F.normalize(f.float(), dim=-1).cpu().numpy(); p += B
        if (p // a.bs) % 50 == 0: print(f"[bge {a.shard}] {p}/{len(idx)}", flush=True)
np.save(a.out, out); print(f"[bge {a.shard}] XONG", flush=True)
