"""Đọc dữ liệu, chạy worker trên nhiều GPU, ghi file nộp."""
import csv, io, json, os, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

WORKERS = Path(__file__).parent / "workers"


def sig(x):
    return str(x).strip().split(":")[-1]


def zscore(m):
    return (m - m.mean(1, keepdims=True)) / np.clip(m.std(1, keepdims=True), 1e-6, None)


class Data:
    """queries.csv, images.csv, para_neighbors.npz và thư mục ảnh."""

    def __init__(self, data_dir, img_dir):
        d = Path(data_dir)
        self.queries_csv, self.images_csv, self.img_dir = d / "queries.csv", d / "images.csv", Path(img_dir)
        self.q, self.g = pd.read_csv(self.queries_csv), pd.read_csv(self.images_csv)
        self.n_q, self.n_g = len(self.q), len(self.g)
        self.ref1 = self.q.reference_image_id.astype(str).values
        self.ref2 = self.q.reference_image_id_2.fillna("").astype(str).str.strip().values
        self.multi = self.ref2 != ""
        z = np.load(d / "para_neighbors.npz")
        self.ni, self.nj, self.nw = z["i"], z["j"], z["w"].astype(np.float32)
        self.nb = [[] for _ in range(self.n_q)]
        for a, b, w in zip(self.ni, self.nj, self.nw):
            self.nb[int(a)].append((int(b), float(w)))
        self._families()

    def _families(self):
        """Nhóm các câu cùng ảnh tham chiếu và cùng ý định."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        ok = (self.ref1[self.ni] == self.ref1[self.nj]) & (self.ref2[self.ni] == self.ref2[self.nj])
        e = np.ones(int(ok.sum()))
        n, self.fam = connected_components(coo_matrix((e, (self.ni[ok], self.nj[ok])), shape=(self.n_q, self.n_q)), directed=False)
        self.groups = [np.where(self.fam == f)[0] for f in range(n)]


def n_shards():
    import torch
    return max(1, torch.cuda.device_count())


def run_worker(script, args, shard_files, log_dir):
    """Chạy một worker cho mỗi GPU, dừng nếu có worker lỗi."""
    n, procs = len(shard_files), []
    for s, f in enumerate(shard_files):
        cmd = [sys.executable, str(WORKERS / script), "--shard", s, "--nshard", n, "--out", f, *args]
        log = open(Path(log_dir) / f"{Path(f).stem}.log", "a")
        procs.append((subprocess.Popen([str(c) for c in cmd], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(s)), stdout=log, stderr=subprocess.STDOUT), log))
    t0 = time.time()
    for p, log in procs:
        code = p.wait(); log.close()
        if code:
            raise RuntimeError(Path(log.name).read_text()[-3000:])
    print(f"[{script}] {Path(shard_files[0]).stem}: {(time.time() - t0) / 60:.1f} phút", flush=True)


def score_pairs(name, model, top, seed, data, work, queries_csv=None, deadline=0):
    """Chấm các ô NaN của `seed` (hàng = câu, cột = ảnh trong `top`). Bị ngắt thì chạy lại là tiếp tục."""
    from .config import CORE_PROCESSOR, MODELS
    out = work / f"{name}.npy"
    if out.exists():
        return np.load(out)
    n = n_shards(); shards = [work / f"{name}_shard{s}.npy" for s in range(n)]
    np.save(work / f"{name}_top.npy", top)
    for f in shards:
        if not f.exists():
            np.save(f, seed.astype(np.float32))
    repo, prompt = MODELS[model]
    run_worker("vlm_worker.py", ["--model", CORE_PROCESSOR if model == "core" else repo, "--delta", work / f"delta_{model}.pt", "--prompt", prompt,
                                 "--top50", work / f"{name}_top.npy", "--queries", queries_csv or data.queries_csv, "--images", data.images_csv,
                                 "--img_dir", data.img_dir, "--topk", top.shape[1], "--deadline", deadline], shards, work)
    parts = [np.load(f) for f in shards]; x = parts[0].copy(); rows = np.arange(len(x))
    for s in range(n):
        x[rows % n == s] = parts[s][rows % n == s]
    if np.isnan(x).any():
        raise SystemExit(f"{name}: còn {int(np.isnan(x).sum()):,} cặp chưa chấm, chạy lại lệnh này để tiếp tục")
    np.save(out, x)
    return x


def write_submission(order, data, path):
    ids, buf = data.g.image_id.astype(str).tolist(), io.StringIO()
    w = csv.writer(buf); w.writerow(["input_id", "image_ids"])
    for q, row in zip(data.q.input_id.astype(str), order[:, :50]):
        c = [ids[int(j)] for j in row]
        assert len(set(c)) == 50
        w.writerow([q, json.dumps(c)])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", buf.getvalue())
    print("Đã ghi", path)
