"""Chạy toàn bộ pipeline private (PinPoint). Các bước đã xong được dùng lại từ --work."""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cir.private import config as C
from cir.private import rerank, stage1
from cir.private.common import WORKERS, Data, write_submission


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="thư mục có queries.csv, images.csv, para_neighbors.npz")
    ap.add_argument("--images", required=True, help="thư mục ảnh PinPoint")
    ap.add_argument("--embs", required=True, help="thư mục có zs/ và ft/ (embedding Stage 1)")
    ap.add_argument("--work", default="work"); ap.add_argument("--out", default="submission.zip")
    ap.add_argument("--depth", type=int, default=100, choices=C.DEPTH_STEPS); ap.add_argument("--core-weight", type=float, default=C.W_CORE)
    ap.add_argument("--core-top", type=int, default=C.CORE_M); ap.add_argument("--core-reps", type=int, default=C.CORE_REPS)
    ap.add_argument("--no-core", action="store_true"); ap.add_argument("--hours", type=float, default=0, help="dừng chấm sau số giờ này, 0 = không giới hạn")
    a = ap.parse_args(); C.CORE_M, C.CORE_REPS = a.core_top, a.core_reps; work = Path(a.work).resolve(); work.mkdir(parents=True, exist_ok=True); deadline = time.time() + a.hours * 3600 if a.hours else 0
    used = [n for n in C.MODELS if n != "core" or not a.no_core]; total = C.LORA_STAGE1 + C.BGE_PARAMS
    for n in used:   # mỗi model đích = backbone chung + phần chênh lệch hạng thấp
        f = work / f"delta_{n}.pt"
        if not f.exists() or not Path(f"{f}.json").exists():
            subprocess.run([sys.executable, str(WORKERS / "delta.py"), "--target", C.MODELS[n][0], "--out", str(f)], check=True)
        d = json.loads(Path(f"{f}.json").read_text()); total += d["params"]; backbone = d["base_params"]
    total += backbone; print(f"Tổng tham số: {total / 1e9:.3f}B"); assert total < C.LIMIT
    data = Data(a.data, a.images); stage1.encode_all(data, work); idx, score = stage1.search(data, a.embs, work)
    judges = {n: rerank.judge_scores(n, idx, data, work, a.depth, deadline) for n in rerank.JUDGES}
    order, blend = rerank.base_ranking(idx, score, judges, data)
    if not a.no_core:
        order = rerank.merge_core(order, blend, rerank.core_scores(order, data, work, deadline), data, a.core_weight)
    write_submission(order, data, a.out)


if __name__ == "__main__":
    main()
