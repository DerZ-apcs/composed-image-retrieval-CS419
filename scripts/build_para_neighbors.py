"""Tạo para_neighbors.npz (i, j, w): các câu có khả năng cùng ý, không dùng nhãn.

Theo cell 6 và 6P của notebooks/06_private_v4_paraphrase.ipynb. Lượt tìm đầu trộn 0.75 zs + 0.25 ft rồi mở rộng truy vấn.
Câu j là láng giềng của i nếu cách nhau không quá 5 (cả vị trí lẫn số trong input_id) và top-20 trùng ít nhất 15%; w là tỉ lệ trùng.
Bản đã nộp: trung bình 4.29 láng giềng/câu, 4.4% câu không có láng giềng nào. Dùng --check để so với file gốc.
"""
import argparse
from pathlib import Path
import numpy as np


def neighbors(top, ids=None, window=5, min_overlap=0.15):
    n, k = top.shape; ids = np.arange(n) if ids is None else ids; sets = [set(r.tolist()) for r in top]
    out = [(i, j, len(sets[i] & sets[j]) / k) for i in range(n) for j in range(max(0, i - window), min(n, i + window + 1)) if i != j and abs(int(ids[j]) - int(ids[i])) <= window]
    out = [t for t in out if t[2] >= min_overlap]
    return np.array([t[0] for t in out], int), np.array([t[1] for t in out], int), np.array([t[2] for t in out], np.float32)


def first_pass(embs, q, g, w=(0.75, 0.25), m=4, alpha=3.0, qe_w=0.45, topk=50):
    """Lượt tìm đầu (bản 0.219). Nhánh ft ở đây dùng query_embs_private.npy, chưa có CIR_PROMPT, đúng như lúc nộp."""
    import torch
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"; gs, qs = [], []
    for s in ("zs", "ft"):
        d = Path(embs) / s
        gs.append(torch.from_numpy(np.concatenate([np.load(f) for f in sorted((d / "chunks_gallery").glob("chunk_*.npy"))])).to(dev).float())
        qs.append(torch.from_numpy(np.load(d / "query_embs_private.npy")).to(dev).float())
    assert len(gs[0]) == len(gs[1]) == len(g) and len(qs[0]) == len(qs[1]) == len(q)
    pos = {x: i for i, x in enumerate(g.image_id.astype(str))}
    refs = [[pos[x] for x in (a, b) if x in pos] for a, b in zip(q.reference_image_id.astype(str), q.reference_image_id_2.fillna("").astype(str))]
    top = np.zeros((len(q), topk), np.int64)
    with torch.inference_mode():
        for i in range(0, len(q), 512):
            e = min(i + 512, len(q))

            def total(b):
                s = w[0] * (b[0] @ gs[0].T) + w[1] * (b[1] @ gs[1].T)
                for r, k in enumerate(range(i, e)):
                    for x in refs[k]:
                        s[r, x] = -1e9
                return s
            b = [x[i:e] for x in qs]; v, ix = torch.topk(total(b), m, 1); wt = v.clamp(min=0).pow(alpha).unsqueeze(-1)
            b = [F.normalize(x + qe_w * (wt * y[ix]).sum(1), dim=-1) for x, y in zip(b, gs)]
            top[i:e] = torch.topk(total(b), topk, 1)[1].cpu().numpy()
    return top


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="thư mục có queries.csv, images.csv"); ap.add_argument("--embs", help="thư mục có zs/ và ft/")
    ap.add_argument("--top", help="stage1_top50_indices.npy có sẵn, thay cho --embs"); ap.add_argument("--out", help="mặc định: DATA/para_neighbors.npz"); ap.add_argument("--check")
    a = ap.parse_args(); assert a.embs or a.top, "cần --embs hoặc --top"
    q, g = pd.read_csv(Path(a.data) / "queries.csv"), pd.read_csv(Path(a.data) / "images.csv")
    top = np.load(a.top) if a.top else first_pass(a.embs, q, g)
    ids = q.input_id.astype(str).str.extract(r"(\d+)$")[0].astype(int).values
    i, j, w = neighbors(top[:, :20], ids); np.savez(a.out or Path(a.data) / "para_neighbors.npz", i=i, j=j, w=w)
    c = np.bincount(i, minlength=len(q)); print(f"{len(i):,} cặp | trung bình {c.mean():.2f} láng giềng/câu | {(c == 0).mean() * 100:.1f}% câu không có")
    if a.check:
        z = np.load(a.check); old = {(int(x), int(y)): float(v) for x, y, v in zip(z["i"], z["j"], z["w"])}; new = {(int(x), int(y)): float(v) for x, y, v in zip(i, j, w)}
        both = old.keys() & new.keys(); print(f"file cũ {len(old):,} cặp | trùng {len(both):,} | lệch w lớn nhất {max((abs(old[p] - new[p]) for p in both), default=0):.4f}")
