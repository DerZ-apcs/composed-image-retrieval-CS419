"""Pipeline của bản 0.2766, viết lại cho MỘT câu hỏi trực tiếp.

Giống bản nộp: 5 tín hiệu Stage 1, query expansion, hai judge, Core-Reranker và mọi trọng số (lấy từ cir/private/config.py).
Khác bản nộp:
  - judge chỉ chấm N ảnh đầu (mặc định 15, bản nộp 100) để trả lời trong vài giây;
  - người dùng chỉ gõ một câu, nên các câu cùng ý do Qwen3-VL-2B-Instruct (cũng là judge rrB) tự viết;
  - ẩn bản sao của ảnh gốc nằm dưới mã khác; có thể nghiêng về một trong hai ảnh gốc (tính năng mới, chưa đo điểm).
"""
import gc, math, re, threading, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageFile

from cir.private import config as C
from cir.private.common import sig, zscore
from cir.private.workers import encode_zs_ft as Z

ImageFile.LOAD_TRUNCATED_IMAGES = True
GAL = "Represent the user's input."
TXT = "Given a description of a target image, retrieve images that match it."
QRY = {1: "Given a reference image and a modification request, retrieve images that satisfy the request.",
       2: "Given two reference images and a request that combines them, retrieve images that satisfy the request."}
JUDGE_SYS = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
REWRITE = ("Rewrite the image search request below in 3 different ways. Keep the exact meaning and every detail, add nothing new. "
           "Write one rewrite per line, with no numbering and no extra text.\n\nRequest: ")
BALANCE = 0.5          # mức nghiêng tối đa về một ảnh gốc
TOPK = 100
REPORT_PARAMS_B = 2.903  # backbone chung + các phần chênh lệch, xem report


class Cancelled(Exception):
    pass


def clean(t):
    t = re.sub(r"<\s*img\s*1\s*>", "the first image", str(t), flags=re.I)
    return re.sub(r"<\s*img\s*2\s*>", "the second image", t, flags=re.I).strip()


def load32(p, max_pixels, small):
    """Như enc.py (small=32, không phóng to) và vlm_worker.py (small=64)."""
    try:
        with Image.open(p) as im:
            img = im.convert("RGB")
    except Exception:
        img = Image.new("RGB", (256, 256))
    w, h = img.size; s = min(1.0, math.sqrt(max_pixels / (w * h)))
    size = max(small, round(w * s / 32) * 32), max(small, round(h * s / 32) * 32)
    return img if size == img.size else img.resize(size, Image.BICUBIC)


def parse_rewrites(out, original, limit=3):
    """Lấy từng dòng, bỏ số thứ tự, câu trùng và câu dài bất thường."""
    seen, res = {original.strip().lower().rstrip(".")}, []
    for line in out.splitlines():
        t = re.sub(r"^\s*(?:[-*•]|\d+[.):])\s*", "", line); t = re.sub(r"^\W*(?:\w+\s+){0,2}(?:request|rewrite|query)\s*\d*\W*:\W*", "", t, flags=re.I).strip().strip('"“”').strip()
        k = t.lower().rstrip(".")
        if len(t) < 3 or k in seen or t.endswith(":") or len(t) > 3 * len(original) + 60:
            continue
        seen.add(k); res.append(t)
    return res[:limit]


def same_picture(a, b):
    """Hai file có phải cùng một bức ảnh (chỉ khác kích thước, độ nén)? Ảnh khác màu hoặc khác chi tiết thì không."""
    ra, rb = a.width / a.height, b.width / b.height
    if abs(math.log(ra / rb)) > 0.05:
        return False
    x, y = (np.asarray(i.convert("RGB").resize((64, 64), Image.BOX), np.float32) for i in (a, b)); d = np.abs(x - y)
    return bool(d.mean() < 6 and np.percentile(d.max(2), 99) < 30)


def features(im):
    """Điểm đặc trưng ORB của ảnh thu về cạnh dài 320."""
    import cv2
    a = np.asarray(im.convert("RGB")); k = 320 / max(a.shape[:2]); a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return (a, *cv2.ORB_create(1500, fastThreshold=7).detectAndCompute(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), None))


def same_photo(A, B):
    """Cùng một bức ảnh nhưng bị cắt lại, thêm viền, chụp màn hình hoặc chỉnh sáng? Căn chỉnh B theo A rồi so phần chồng nhau.
    Khung hình khác của cùng buổi chụp, hoặc cùng món đồ nhưng khác màu, thì không."""
    import cv2
    (a, ka, da), (b, kb, db) = A, B
    if da is None or db is None or min(len(ka), len(kb)) < 20:
        return False
    M = [p[0] for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(M) < 100:
        return False
    T, ok = cv2.estimateAffinePartial2D(np.float32([kb[m.queryIdx].pt for m in M]), np.float32([ka[m.trainIdx].pt for m in M]), method=cv2.RANSAC, ransacReprojThreshold=3)
    if T is None or ok.sum() < 250:
        return False
    size = a.shape[1], a.shape[0]; W = cv2.warpAffine(b, T, size); K = cv2.erode(cv2.warpAffine(np.full(b.shape[:2], 255, np.uint8), T, size), np.ones((5, 5))) > 250
    if K.mean() < 0.4:
        return False
    x, y = (cv2.blur(i, (9, 9)).astype(np.float32)[K] for i in (a, W))
    for c in range(3):          # bỏ khác biệt sáng tối đều trên cả ảnh
        g, o = np.polyfit(y[::7, c], x[::7, c], 1); y[:, c] = np.clip(g * y[:, c] + o, 0, 255)
    return bool(np.abs(x - y).max(1).mean() < 15)


def fuse(q, others):
    """Cộng trung bình các câu cùng ý, như _paraphrase_mean của Stage 1 (các câu nặng như nhau)."""
    import torch.nn.functional as F
    return F.normalize(q + sum(others) / len(others), dim=-1) if others else q


def blend(stage1, judges, weight, multi):
    """Điểm trộn Stage 1 + judge cho một câu (base_ranking, không có câu cùng nhóm để làm mượt)."""
    z = lambda x: zscore(np.asarray(x, np.float64)[None])[0]
    w = weight * (C.W_JUDGE_MULTI / C.W_JUDGE if multi else 1.0)
    return (1 - w) * z(stage1) + w * z(sum(z(j) for j in judges))


def merge_core(score, core, multi):
    z = lambda x: zscore(np.asarray(x, np.float64)[None])[0]
    u = C.W_CORE * (C.W_JUDGE_MULTI / C.W_JUDGE if multi else 1.0)
    return (1 - u) * z(score) + u * z(core)


class Judge:
    """Một reranker yes/no: backbone chung + phần chênh lệch hạng thấp (delta). Không có delta thì nạp model gốc."""

    def __init__(self, name, delta, dev, generate=False):
        import torch
        from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText, AutoProcessor
        repo, self.style = C.MODELS[name]; self.name, self.dev, self.gen = name, dev, None
        self.dt = torch.float16 if "cuda" in str(dev) else torch.float32
        self.proc = AutoProcessor.from_pretrained(C.CORE_PROCESSOR if name == "core" else repo); self.proc.tokenizer.padding_side = "left"
        if delta:
            P = torch.load(delta, map_location="cpu", weights_only=True); m = AutoModel.from_pretrained(Z.MODEL, dtype=torch.bfloat16); sd = m.state_dict()
            for k, d in P["delta"].items():
                x = d[1].to(dev).float(); x = x if d[0] == "full" else x @ d[2].to(dev).float()
                sd[k].copy_((sd[k].to(dev).float() + x).to(sd[k].dtype).cpu())
            head = P["head"].detach().clone(); del P, sd
        else:
            f = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16); V = self.proc.tokenizer.get_vocab(); H = f.get_output_embeddings().weight
            head = (H[V["yes"]].float() - H[V["no"]].float()).detach().clone(); m = f.model; del f, H
        self.m, self.head = m.to(dev, dtype=self.dt).eval(), head.to(dev).float(); gc.collect()
        if generate:
            cfg = AutoConfig.from_pretrained(repo)
            if getattr(cfg, "tie_word_embeddings", False) or getattr(cfg.text_config, "tie_word_embeddings", False):
                with torch.device("meta"):
                    f = AutoModelForImageTextToText.from_config(cfg)
                f.lm_head.weight = self.m.get_input_embeddings().weight      # dùng chung trọng số, không tốn thêm bộ nhớ
            else:
                f = AutoModelForImageTextToText.from_pretrained(repo, dtype=self.dt); f.lm_head.to(dev)
            f.model = self.m; self.gen = f.eval(); gc.collect()

    def _prompt(self, text, n):
        T, IM = (lambda s: {"type": "text", "text": s}), {"type": "image"}
        if self.style == "official":
            msg = [{"role": "system", "content": [T(JUDGE_SYS)]},
                   {"role": "user", "content": [T("<Instruct>: " + QRY[n]), T("<Query>:")] + [IM] * n + [T(text), T("\n<Document>:"), IM]}]
        else:
            msg = [{"role": "user", "content": [T("Query image:" if n == 1 else "Query images:")] + [IM] * n + [T("\nCandidate image:"), IM,
                    T(f"\nGiven the query image and the instruction: {text}, is the candidate image relevant? Answer with 'yes' or 'no' only.")]}]
        return self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def score(self, text, refs, cands, step=lambda n: None, bs=4):
        import torch
        px = 256 * 32 * 32; R = [load32(p, px, 64) for p in refs]; txt, out = self._prompt(clean(text), len(R)), []
        for s in range(0, len(cands), bs):
            ims = [R + [load32(p, px, 64)] for p in cands[s:s + bs]]
            x = self.proc(text=[txt] * len(ims), images=[i for y in ims for i in y], padding=True, return_tensors="pt", do_resize=False).to(self.dev)
            with torch.inference_mode(), torch.autocast(torch.device(self.dev).type, dtype=torch.float16, enabled=self.dt == torch.float16):
                h = self.m(**x, use_cache=False).last_hidden_state[:, -1].float()
            out.append((h @ self.head).cpu().numpy()); step(len(ims))
        v = np.concatenate(out); bad = ~np.isfinite(v)
        if bad.any():
            print(f"[{self.name}] {bad.sum()} cặp bị NaN ở fp16, thay bằng điểm trung bình", flush=True); v[bad] = v[~bad].mean() if (~bad).any() else 0.0
        return v

    def rewrite(self, text):
        import torch
        msg = [{"role": "user", "content": [{"type": "text", "text": REWRITE + clean(text)}]}]
        x = self.proc(text=[self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)], return_tensors="pt").to(self.dev)
        with torch.inference_mode(), torch.autocast(torch.device(self.dev).type, dtype=torch.float16, enabled=self.dt == torch.float16):
            y = self.gen.generate(**x, max_new_tokens=160, do_sample=False)
        return parse_rewrites(self.proc.tokenizer.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True), text)


class Engine:
    mode = "live"

    def __init__(self, data, images, embs, off, bge, lora, deltas=None, core=True):
        import pandas as pd, torch
        n = torch.cuda.device_count(); self.d0, self.d1 = ("cuda:0", f"cuda:{min(1, n - 1)}") if n else ("cpu", "cpu")
        self.gpu = f"{torch.cuda.get_device_name(0)} x{n}" if n else "CPU"; self.dt = torch.float16 if n else torch.float32
        self.ids = [sig(x) for x in pd.read_csv(Path(data) / "images.csv").image_id]; self.pos = {x: i for i, x in enumerate(self.ids)}; self.images = Path(images)
        self.lock1, self.lock2 = threading.Lock(), threading.Lock(); n_g = len(self.ids)
        self._load_index(Path(embs), off, bge, n_g); print("Đã nạp index", n_g, flush=True)
        self._load_encoders(lora); print("Đã nạp model Stage 1", flush=True)
        d = lambda k: next((p for p in [Path(deltas or "/none") / f"delta_{k}.pt"] if p.exists()), None)
        self.shared = all(d(k) for k in ("rrA", "rrB", "core")[:3 if core else 2])
        self.rrA, self.rrB = Judge("rrA", d("rrA"), self.d0), Judge("rrB", d("rrB"), self.d1, generate=True)
        self.core = Judge("core", d("core"), self.d1) if core else None; print("Đã nạp reranker", flush=True)

    def _load_index(self, embs, off, bge, n_g):
        import torch
        cat = lambda s: np.concatenate([np.load(f) for f in sorted((embs / s / "chunks_gallery").glob("chunk_*.npy"))])
        O, B = np.load(off, mmap_mode="r"), np.load(bge, mmap_mode="r"); assert len(O) == len(B) > n_g, (len(O), len(B), n_g)
        spread = lambda E: (np.asarray(E[n_g:n_g + 300], np.float32) @ np.asarray(E[:n_g:20], np.float32).T).std(1).mean()
        w_bge = C.W_BGE * float(spread(O) / spread(B)); self.check = {"off": np.asarray(O[n_g:n_g + 8], np.float32), "bge": np.asarray(B[n_g:n_g + 8], np.float32)}
        self.check["zs"], self.check["ft"] = (np.load(embs / f, mmap_mode="r")[:8].astype(np.float32) for f in ("zs/query_embs_private.npy", "ft/query_embs_private_cirprompt.npy"))
        put = lambda x, dev: torch.from_numpy(np.array(x, np.float16)).to(dev).float()
        self.g = {"off": put(O[:n_g], self.d0), "zs": put(cat("zs"), self.d0), "ft": put(cat("ft"), self.d0), "bge": put(B[:n_g], self.d1)}; self.g["txt"] = self.g["off"]
        assert all(len(x) == n_g for x in self.g.values()), {k: len(v) for k, v in self.g.items()}
        self.w = {"off": C.W_OFF, "zs": C.W_ZS, "ft": C.W_FT, "txt": C.W_TXT, "bge": w_bge}

    def _load_encoders(self, lora):
        import torch
        from peft import PeftModel
        from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor
        self.proc = AutoProcessor.from_pretrained(Z.MODEL); self.proc.tokenizer.padding_side = "left"
        m = PeftModel.from_pretrained(AutoModel.from_pretrained(Z.MODEL, dtype=self.dt), lora); n = 0
        for k, p in m.named_parameters():       # một backbone cho cả zs lẫn ft: bật/tắt LoRA thay vì giữ hai bản
            if "lora_B" in k:
                p.data.mul_(Z.ALPHA); n += 1
        assert n, "LoRA chưa được nạp"; self.emb = m.to(self.d0).eval()
        self.clip = CLIPModel.from_pretrained("BAAI/BGE-VL-large", dtype=self.dt).to(self.d1).eval(); self.cproc = CLIPProcessor.from_pretrained("BAAI/BGE-VL-large")

    # ---------- encode ----------
    def _qwen(self, conv, ims, gen, lora):
        import contextlib, torch
        import torch.nn.functional as F
        x = self.proc(text=[self.proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=gen)], images=ims or None, return_tensors="pt").to(self.d0)
        with torch.inference_mode(), torch.autocast(torch.device(self.d0).type, dtype=torch.float16, enabled=self.dt == torch.float16), (contextlib.nullcontext() if lora else self.emb.disable_adapter()):
            return F.normalize(self.emb(**x).last_hidden_state[:, -1].float(), dim=-1)

    def _official(self, paths, text, ins):
        c = [{"type": "image"}] * len(paths) + ([{"type": "text", "text": clean(text)}] if text else [])
        return self._qwen([{"role": "system", "content": [{"type": "text", "text": ins}]}, {"role": "user", "content": c}], [load32(p, 128 * 32 * 32, 32) for p in paths], True, False)

    def _bge(self, paths, text):
        import torch
        import torch.nn.functional as F
        pool = lambda o: o.pooler_output if hasattr(o, "pooler_output") else o[1]
        with torch.inference_mode():
            f = 0
            if paths:
                pv = self.cproc(images=[Image.open(p).convert("RGB") for p in paths], return_tensors="pt")["pixel_values"].to(self.d1, self.dt)
                f = f + self.clip.visual_projection(pool(self.clip.vision_model(pixel_values=pv))).sum(0, keepdim=True)
            if text:
                x = self.cproc(text=[clean(text)], return_tensors="pt", truncation=True, max_length=77).to(self.d1)
                f = f + self.clip.text_projection(pool(self.clip.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"])))
            return F.normalize(f.float(), dim=-1)

    def encode(self, paths, text):
        """{tên tín hiệu: vector}. Thiếu ảnh hoặc thiếu chữ thì chỉ dùng các tín hiệu phù hợp."""
        if not paths:
            return {"txt": self._official([], text, TXT), "bge": self._bge([], text)}
        ims = [Z.load_rgb(p) for p in paths]; n = len(paths)
        q = {"off": self._official(paths, text, QRY[n] if text else GAL), "zs": self._qwen(Z.message(n, text, "plain" if text else "image"), ims, False, False),
             "ft": self._qwen(Z.message(n, text, "train" if text else "image"), ims, False, True), "bge": self._bge(paths, text)}
        if text:
            q["txt"] = self._official([], text, TXT)
        return q

    # ---------- tìm kiếm ----------
    def search(self, qs, hide=(), topk=TOPK):
        import torch
        import torch.nn.functional as F
        tw = sum(self.w[k] for k in qs) / sum(self.w.values()); hide = list(hide)

        def total(qs):
            s = sum(self.w[k] / tw * (q.to(self.g[k].device) @ self.g[k].T).to(self.d0) for k, q in qs.items())
            if hide:
                s[0, hide] = -1e9
            return s
        with torch.inference_mode():
            v, ix = torch.topk(total(qs), C.QE_M, 1); wt = v.clamp(min=0).pow(C.QE_A)[..., None]
            qs = {k: F.normalize(q.to(self.g[k].device) + C.QE_W * (wt.to(self.g[k].device) * self.g[k][ix.to(self.g[k].device)]).sum(1), dim=-1) for k, q in qs.items()}
            v, ix = torch.topk(total(qs), min(topk, len(self.ids) - len(hide)), 1)
        return ix[0].cpu().numpy(), v[0].cpu().numpy()

    def path(self, i):
        return self.images / f"{self.ids[i]}.jpg"

    def copies(self, paths):
        """Các ảnh trong kho là cùng một bức với ảnh gốc: xét 24 ảnh gần nhất. Không có OpenCV thì chỉ bắt được bản giống hệt."""
        import torch
        try:
            import cv2  # noqa: F401
        except ImportError:
            cv2 = None
        out = set()
        for p in paths:
            with torch.inference_mode():
                near = torch.topk(self._official([p], "", GAL) @ self.g["off"].T, min(24, len(self.ids)), 1).indices[0].tolist()
            a = Image.open(p).convert("RGB"); A = features(a) if cv2 else None
            for i in near:
                try:
                    b = Image.open(self.path(i)); b.load()
                    if same_picture(a, b) or (cv2 and same_photo(A, features(b))):
                        out.add(i)
                except OSError:
                    pass
        return out

    # ---------- chạy một câu ----------
    def stage1(self, o, st):
        """Trả kết quả đầu tiên. o: text, paths, own (chỉ số ảnh gốc trong kho), hide_copies, balance."""
        with self.lock1:
            t = time.perf_counter(); st["q"] = self.encode(o["paths"], o["text"]); st["ms"]["encode"] = (time.perf_counter() - t) * 1000
            if len(o["paths"]) == 2 and o["balance"]:
                st["lean"] = (abs(o["balance"]) * BALANCE, self.encode([o["paths"][int(o["balance"] > 0)]], ""))
                st["q"] = self._lean(st["q"], st["lean"])
            t = time.perf_counter(); st["hide"] = set(o["own"])
            if o["hide_copies"] and o["paths"]:
                st["hide"] |= self.copies(o["paths"])
            st["ms"]["copies"] = (time.perf_counter() - t) * 1000; t = time.perf_counter()
            r = self.search(st["q"], st["hide"]); st["ms"]["search"] = (time.perf_counter() - t) * 1000
        return r

    @staticmethod
    def _lean(q, lean):
        import torch.nn.functional as F
        w, e = lean; return {k: F.normalize(v + w * e[k], dim=-1) if k in e else v for k, v in q.items()}

    def paraphrase(self, o, st):
        with self.lock2:
            t = time.perf_counter(); st["rewrites"] = self.rrB.rewrite(o["text"])
        if not st["rewrites"]:
            return None
        with self.lock1:
            E = [self.encode(o["paths"], x) for x in st["rewrites"]]
            if "lean" in st:
                E = [self._lean(e, st["lean"]) for e in E]
            r = self.search({k: fuse(q, [e[k] for e in E]) for k, q in st["q"].items()}, st["hide"])
        st["ms"]["paraphrase"] = (time.perf_counter() - t) * 1000
        return r

    def rerank(self, idx, score, o, step):
        """Hai judge chạy song song trên hai GPU. Trả về (thứ hạng mới, điểm trộn) của N ảnh đầu."""
        k = min(o["cands"], len(idx)); P = [self.path(i) for i in idx[:k]]; res, err = {}, []

        def run(j):
            try:
                res[j.name] = j.score(o["text"], o["paths"], P, step)
            except BaseException as e:
                err.append(e)
        with self.lock2:
            th = [threading.Thread(target=run, args=(j,)) for j in (self.rrA, self.rrB)]
            [t.start() for t in th]; [t.join() for t in th]
        if err:
            raise err[0]
        s = blend(score[:k], [res["rrA"], res["rrB"]], o["weight"], len(o["paths"]) == 2); r = np.argsort(-s, kind="stable")
        return idx[:k][r], s[r]

    def core_rerank(self, idx, score, o, step):
        with self.lock2:
            c = self.core.score(o["text"], o["paths"], [self.path(i) for i in idx], step)
        s = merge_core(score, c, len(o["paths"]) == 2); r = np.argsort(-s, kind="stable")
        return idx[r], s[r]

    def memory_gb(self):
        import torch
        return [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]

    def selfcheck(self, queries_csv):
        """Encode lại 8 câu đầu của bộ private rồi so với embedding đã nộp. Trả về cosine thấp nhất mỗi tín hiệu."""
        import pandas as pd
        q = pd.read_csv(queries_csv, dtype=str).fillna("").head(8); low = {}
        for i, r in enumerate(q.itertuples()):
            refs = [self.images / f"{sig(x)}.jpg" for x in (r.reference_image_id, r.reference_image_id_2) if x.strip()]
            e = self.encode(refs, str(r.instruction))
            for k, old in self.check.items():
                low[k] = min(low.get(k, 1.0), float((e[k][0].cpu().numpy() * old[i]).sum() / np.linalg.norm(old[i])))
        return low
