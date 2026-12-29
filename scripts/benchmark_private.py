"""Đo độ trễ mỗi câu và bộ nhớ GPU cao nhất của pipeline private, trên một GPU.

Chọn ngẫu nhiên --n câu, chạy đúng các bước của bản 0.2766 (5 lượt encode, tìm kiếm, hai judge trên top 100, Core-Reranker trên top 30).
File nộp chỉ có 50 ảnh mỗi câu nên thời gian mỗi cặp của judge được đo trên top 50 rồi nhân với 100.
Không tính thời gian nạp model và tạo index. Ảnh ứng viên lấy từ file nộp (--submission), chỉ để đo thời gian, không tính điểm.
In ra kết quả và ghi vào WORK/benchmark.json.
"""
import argparse, csv, io, json, os, re, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cir.private import config as C
from cir.private.common import WORKERS, sig
from cir.private.workers import encode_zs_ft as Z

QRY = {1: "Given a reference image and a modification request, retrieve images that satisfy the request.",
       2: "Given two reference images and a request that combines them, retrieve images that satisfy the request."}
TXT = "Given a description of a target image, retrieve images that match it."
AVG_PAIRS, MAX_PAIRS = 104, 230      # số cặp trung bình mỗi câu của bản 0.2766 nhờ chia sẻ điểm giữa các câu cùng ý; không chia sẻ là 230


def read_candidates(path):
    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            text = z.read("submission.csv").decode()
    else:
        text = Path(path).read_text()
    return {r["input_id"]: json.loads(r["image_ids"]) for r in csv.DictReader(io.StringIO(text))}


def timed(fn, *a):
    import torch
    torch.cuda.synchronize(); t = time.perf_counter(); out = fn(*a); torch.cuda.synchronize()
    return out, (time.perf_counter() - t) * 1000


def stage1(rows, img, n_g):
    """Encode từng câu một (batch 1) bằng cả hai model, rồi tìm trên index cùng kích thước thật."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor
    torch.cuda.reset_peak_memory_stats()
    proc = AutoProcessor.from_pretrained(Z.MODEL); proc.tokenizer.padding_side = "left"
    m = AutoModel.from_pretrained(Z.MODEL, dtype=torch.float16).to("cuda").eval()
    bge, bproc = CLIPModel.from_pretrained("BAAI/BGE-VL-large", dtype=torch.float16).to("cuda").eval(), CLIPProcessor.from_pretrained("BAAI/BGE-VL-large")
    pool = lambda o: o.pooler_output if hasattr(o, "pooler_output") else o[1]

    def qwen(conv, paths, gen):
        text = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=gen)
        x = proc(text=[text], images=[Z.load_rgb(p) for p in paths] or None, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            return F.normalize(m(**x).last_hidden_state[:, -1].float(), dim=-1)

    def official(paths, t, ins):
        return qwen([{"role": "system", "content": [{"type": "text", "text": ins}]}, {"role": "user", "content": [{"type": "image"}] * len(paths) + [{"type": "text", "text": t}]}], paths, True)

    def bge_enc(paths, t):
        pv = bproc(images=[Z.load_rgb(p) for p in paths], return_tensors="pt")["pixel_values"].to("cuda").half(); x = bproc(text=[t], return_tensors="pt", truncation=True, max_length=77).to("cuda")
        f = bge.visual_projection(pool(bge.vision_model(pixel_values=pv))).sum(0, keepdim=True) + bge.text_projection(pool(bge.text_model(**x)))
        return F.normalize(f.float(), dim=-1)

    def index(d):
        return F.normalize(torch.randn(n_g, d, device="cuda"), dim=-1)      # thời gian tìm không phụ thuộc nội dung vector
    g_qwen, g_bge = [index(2048) for _ in range(3)], index(768)
    w = [C.W_OFF, C.W_ZS, C.W_FT, C.W_TXT, C.W_BGE]

    def search(qs):
        gs = [*g_qwen, g_qwen[0], g_bge]
        v, ix = torch.topk(sum(a * (q @ g.T) for a, q, g in zip(w, qs, gs)), C.QE_M, 1); wt = v.clamp(min=0).pow(C.QE_A).unsqueeze(-1)
        qs = [F.normalize(q + C.QE_W * (wt * g[ix]).sum(1), dim=-1) for q, g in zip(qs, gs)]
        return torch.topk(sum(a * (q @ g.T) for a, q, g in zip(w, qs, gs)), 100, 1)
    enc, srch = [], []
    with torch.inference_mode():
        for k, r in enumerate([rows[0]] * 3 + rows):       # 3 lượt đầu để làm nóng, không tính
            paths, t = [img(x) for x in r["refs"]], r["text"]
            fns = [(official, paths, t, QRY[len(paths)]), (qwen, Z.message(len(paths), t, "plain"), paths, False), (qwen, Z.message(len(paths), t, "train"), paths, False),
                   (official, [], t, TXT), (bge_enc, paths, t)]
            out = [timed(*f) for f in fns]; _, s = timed(search, [q for q, _ in out])
            if k >= 3:
                enc.append(sum(x for _, x in out)); srch.append(s)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del m, bge, g_qwen, g_bge; torch.cuda.empty_cache()
    return {"encode_ms": float(np.mean(enc)), "search_ms": float(np.mean(srch)), "peak_gb": peak}


def judge(name, k, sample, top, a, work):
    delta = Path(a.deltas or work) / f"delta_{name}.pt"
    if not delta.exists():
        subprocess.run([sys.executable, str(WORKERS / "delta.py"), "--target", C.MODELS[name][0], "--out", str(delta)], check=True)
    out = work / f"bench_{name}.npy"; out.unlink(missing_ok=True); np.save(work / "bench_top.npy", top)
    cmd = [sys.executable, WORKERS / "vlm_worker.py", "--model", C.CORE_PROCESSOR if name == "core" else C.MODELS[name][0], "--delta", delta, "--prompt", C.MODELS[name][1],
           "--top50", work / "bench_top.npy", "--queries", sample, "--images", work / "bench_images.csv", "--img_dir", a.images, "--topk", k, "--out", out]
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    assert r.returncode == 0, r.stderr[-3000:]
    pairs, sec, peak = map(float, re.search(r"\[bench\] pairs=(\d+) seconds=([\d.]+) peak_gb=([\d.]+)", r.stdout).groups())
    return {"pairs": pairs, "ms_per_pair": sec / pairs * 1000, "peak_gb": peak}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="thư mục có queries.csv, images.csv"); ap.add_argument("--images", required=True); ap.add_argument("--submission", required=True, help=".zip hoặc .csv đã nộp")
    ap.add_argument("--deltas", help="thư mục có delta_*.pt; bỏ trống thì tạo lại"); ap.add_argument("--work", default="work_bench"); ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args(); work = Path(a.work).resolve(); work.mkdir(parents=True, exist_ok=True)
    import torch
    q, g = pd.read_csv(Path(a.data) / "queries.csv"), pd.read_csv(Path(a.data) / "images.csv"); cand = read_candidates(a.submission)
    s = q.sample(a.n, random_state=0).reset_index(drop=True); s.to_csv(work / "bench_queries.csv", index=False); s["reference_image_id_2"] = s.reference_image_id_2.fillna("").astype(str).str.strip()
    use = sorted({x for i in s.input_id.astype(str) for x in cand[i]}); pos = {x: k for k, x in enumerate(use)}; pd.DataFrame({"image_id": use}).to_csv(work / "bench_images.csv", index=False)
    top = np.array([[pos[x] for x in cand[i][:50]] for i in s.input_id.astype(str)]); img = lambda x: str(Path(a.images) / f"{sig(x)}.jpg")
    rows = [{"refs": [x for x in (r.reference_image_id, r.reference_image_id_2) if x], "text": str(r.instruction)} for r in s.itertuples()]
    res = {"gpu": torch.cuda.get_device_name(0), "dtype": "fp16", "n_queries": a.n, "stage1": stage1(rows, img, len(g))}
    for name, k in (("rrA", 50), ("rrB", 50), ("core", 30)):
        res[name] = judge(name, k, work / "bench_queries.csv", top, a, work); print(name, res[name], flush=True)
    full = sum(res[n]["ms_per_pair"] * k for n, k in (("rrA", 100), ("rrB", 100), ("core", 30))) / 1000; s1 = (res["stage1"]["encode_ms"] + res["stage1"]["search_ms"]) / 1000
    res["latency_no_sharing_s"] = s1 + full; res["latency_average_with_sharing_s"] = s1 + full * AVG_PAIRS / MAX_PAIRS
    res["peak_gb"] = max(res["stage1"]["peak_gb"], *(res[n]["peak_gb"] for n in ("rrA", "rrB", "core")))
    (work / "benchmark.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
