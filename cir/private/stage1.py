"""Stage 1: encode và tìm top 100 ảnh bằng tổ hợp 5 điểm tương đồng."""
import json
from pathlib import Path
import numpy as np
from . import config as C
from .common import n_shards, run_worker, sig


def encode_all(data, work):
    """Encode ảnh + câu bằng Qwen3-VL-Embedding-2B (off_all, txt_0) và BGE-VL-large (bge_all)."""
    path = lambda x: str(data.img_dir / f"{sig(x)}.jpg")
    gal = [{"imgs": [path(x)], "text": ""} for x in data.g.image_id]
    qry = [{"imgs": [path(x) for x in (a, b) if x], "text": str(t)} for a, b, t in zip(data.ref1, data.ref2, data.q.instruction)]
    txt = [{"imgs": [], "text": str(t)} for t in data.q.instruction]
    for name, script, items, extra in (("off_all", "enc.py", gal + qry, []), ("txt_0", "enc.py", txt, ["--bs", "64"]), ("bge_all", "enc_bge.py", gal + qry, [])):
        if (work / f"{name}.npy").exists():
            continue
        f = work / f"{name}_items.json"; f.write_text(json.dumps(items))
        n = n_shards(); sh = [work / f"{name}_part{s}.npy" for s in range(n)]
        run_worker(script, ["--items", f, *extra], sh, work)
        parts = [np.load(p) for p in sh]; x = np.zeros((len(items), parts[0].shape[1]), np.float16)
        for s in range(n):
            x[np.arange(len(items)) % n == s] = parts[s]
        assert np.isfinite(x.astype(np.float32)).all()
        np.save(work / f"{name}.npy", x)


def _paraphrase_mean(q, data):
    """Cộng thêm trung bình có trọng số của các câu cùng ý."""
    q = q.astype(np.float32); agg = np.zeros_like(q)
    np.add.at(agg, data.ni, data.nw[:, None] * q[data.nj])
    ws = np.bincount(data.ni, weights=data.nw, minlength=len(q)).astype(np.float32)[:, None]
    has = ws[:, 0] > 0; out = q.copy(); out[has] = q[has] + agg[has] / ws[has]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _load_dir(d, query_file):
    g = np.concatenate([np.load(f) for f in sorted((Path(d) / "chunks_gallery").glob("chunk_*.npy"))]).astype(np.float16)
    return g, np.load(Path(d) / query_file).astype(np.float16)


def search(data, embs, work, topk=100):
    """embs: thư mục có zs/ (embedding gốc) và ft/ (đã fine-tune LoRA)."""
    import torch
    import torch.nn.functional as F
    fi, fs = work / "stage1_idx.npy", work / "stage1_score.npy"
    if fi.exists() and fs.exists():
        return np.load(fi), np.load(fs)
    n_g, n_q = data.n_g, data.n_q; dev = "cuda" if torch.cuda.is_available() else "cpu"
    g_zs, q_zs = _load_dir(Path(embs) / "zs", "query_embs_private.npy"); g_ft, q_ft = _load_dir(Path(embs) / "ft", "query_embs_private_cirprompt.npy")
    off, bge, q_txt = np.load(work / "off_all.npy"), np.load(work / "bge_all.npy"), np.load(work / "txt_0.npy")
    assert len(off) == len(bge) == n_g + n_q and len(g_zs) == len(g_ft) == n_g
    g_off, q_off, g_bge, q_bge = off[:n_g], off[n_g:], bge[:n_g], bge[n_g:]
    spread = lambda q, g: (q[:300].astype(np.float32) @ g[::20].astype(np.float32).T).std(1).mean()
    w_bge = C.W_BGE * float(spread(q_off, g_off) / spread(q_bge, g_bge))
    spaces = [(q_off, g_off, C.W_OFF), (q_zs, g_zs, C.W_ZS), (q_ft, g_ft, C.W_FT), (q_txt, g_off, C.W_TXT), (q_bge, g_bge, w_bge)]
    gpu = {}
    for _, g, _ in spaces:
        if id(g) not in gpu:
            gpu[id(g)] = torch.from_numpy(g).to(dev).float()
    gs = [gpu[id(g)] for _, g, _ in spaces]; qs_all = [torch.from_numpy(_paraphrase_mean(q, data)).to(dev) for q, _, _ in spaces]
    pos = {g: i for i, g in enumerate(data.g.image_id.astype(str))}
    refs = [[pos[x] for x in (a, b) if x in pos] for a, b in zip(data.ref1, data.ref2)]
    idx, score = np.zeros((n_q, topk), np.int64), np.zeros((n_q, topk), np.float32)
    with torch.inference_mode():
        for i in range(0, n_q, 256):
            e = min(i + 256, n_q)

            def total(qs):
                s = sum(w * (q @ g.T) for q, g, (_, _, w) in zip(qs, gs, spaces))
                for r, k in enumerate(range(i, e)):
                    for x in refs[k]:
                        s[r, x] = -1e9          # không trả lại chính ảnh tham chiếu
                return s
            qs = [q[i:e] for q in qs_all]
            v, ix = torch.topk(total(qs), C.QE_M, 1); wt = v.clamp(min=0).pow(C.QE_A).unsqueeze(-1)
            qs = [F.normalize(q + C.QE_W * (wt * g[ix]).sum(1), dim=-1) for q, g in zip(qs, gs)]
            v, ix = torch.topk(total(qs), topk, 1); idx[i:e], score[i:e] = ix.cpu().numpy(), v.cpu().numpy()
    np.save(fi, idx); np.save(fs, score)
    return idx, score
