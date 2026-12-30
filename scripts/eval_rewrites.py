"""Câu tự viết lại có giúp Stage 1 không? Đo trên CIRR validation, bằng đúng code của demo (app/engine.py).

So hai cấu hình đã chốt trước khi đo: chỉ câu gốc, và câu gốc + tối đa 3 câu tự viết lại (mặc định của demo).
Dòng 1 và 2 câu chỉ để tham khảo. Không chỉnh trọng số nào trên tập này. Mỗi GPU chạy một shard, bị ngắt thì chạy lại là tiếp tục.
"""
import argparse, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ.get("REPO", str(Path(__file__).resolve().parents[1])))
from app import engine as E
from cir.private import config as C


def load_cirr(root, n, seed):
    root = Path(root); one = lambda p: json.loads(next(root.rglob(p)).read_text())
    split, cap = one("*split.rc2.val.json"), one("*cap.rc2.val.json"); gal = sorted(split); have = {}
    for r, _, fs in os.walk(root, followlinks=True):
        for f in fs:
            s, x = os.path.splitext(f)
            if s in split and x.lower() in (".png", ".jpg", ".jpeg"):
                have[s] = os.path.join(r, f)
    miss = [g for g in gal if g not in have]; assert not miss, f"Thiếu {len(miss)}/{len(gal)} ảnh CIRR val, ví dụ {miss[:3]}"
    q = [(str(r["pairid"]), r["reference"], r["caption"], r["target_hard"]) for r in cap]
    return gal, have, q if n >= len(q) else random.Random(seed).sample(q, n)


def worker(a):
    import torch
    gal, have, qs = load_cirr(a.cirr, a.n, a.seed); out = Path(a.out) / f"shard{a.shard}.pkl"; dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    S = pickle.loads(out.read_bytes()) if out.exists() else {"g": {}, "q": {}}
    e = E.Engine.__new__(E.Engine); e.d0 = e.d1 = dev; e.dt = torch.float16 if dev != "cpu" else torch.float32; e._load_encoders(a.lora)
    rrB = E.Judge("rrB", a.delta or None, dev, generate=True); np16 = lambda d: {k: v[0].cpu().numpy().astype(np.float16) for k, v in d.items()}; t = time.time()

    def save():
        tmp = out.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(S)); os.replace(tmp, out)
    for i, g in enumerate(gal):
        if i % a.nshard == a.shard and g not in S["g"]:
            S["g"][g] = np16(e.encode([have[g]], ""))
    save(); print(f"[{a.shard}] xong ảnh, {(time.time() - t) / 60:.1f} phút", flush=True); mine = [q for i, q in enumerate(qs) if i % a.nshard == a.shard]
    for k, (pid, ref, cap, _) in enumerate(mine):
        if pid not in S["q"]:
            rw = rrB.rewrite(cap); S["q"][pid] = {"rw": rw, "e": [np16(e.encode([have[ref]], x)) for x in [cap] + rw]}
        if k % 100 == 99:
            save(); print(f"[{a.shard}] {k + 1}/{len(mine)} câu, {(time.time() - t) / 60:.1f} phút", flush=True)
    save()


def report(a):
    import torch
    gal, _, qs = load_cirr(a.cirr, a.n, a.seed); G, Q = {}, {}
    for p in Path(a.out).glob("shard*.pkl"):
        S = pickle.loads(p.read_bytes()); G.update(S["g"]); Q.update(S["q"])
    assert set(G) >= set(gal) and all(q[0] in Q for q in qs), "Còn thiếu, chạy lại để tiếp tục"
    e = E.Engine.__new__(E.Engine); e.d0 = "cuda:0" if torch.cuda.is_available() else "cpu"; e.ids = gal; pos = {g: i for i, g in enumerate(gal)}
    e.g = {k: torch.from_numpy(np.stack([G[g][k] for g in gal])).to(e.d0).float() for k in ("off", "zs", "ft", "bge")}; e.g["txt"] = e.g["off"]
    vec = lambda d: {k: torch.from_numpy(v)[None].to(e.d0).float() for k, v in d.items()}
    spread = lambda k: (torch.cat([vec(Q[q[0]]["e"][0])[k] for q in qs[:300]]) @ e.g[k].T).std(1).mean().item()
    e.w = {"off": C.W_OFF, "zs": C.W_ZS, "ft": C.W_FT, "txt": C.W_TXT, "bge": C.W_BGE * spread("off") / spread("bge")}; ranks = {}
    for m in range(4):
        r = []
        for pid, ref, _, tgt in qs:
            V = [vec(x) for x in Q[pid]["e"][:m + 1]]; ix, _ = e.search({k: E.fuse(V[0][k], [v[k] for v in V[1:]]) for k in V[0]}, [pos[ref]])
            hit = np.where(ix == pos[tgt])[0]; r.append(int(hit[0]) if len(hit) else 10**6)
        ranks[m] = np.array(r)
    K = (1, 5, 10, 50); rng = np.random.default_rng(0); B = rng.integers(0, len(qs), (5000, len(qs)))
    print(f"\nCIRR validation, {len(qs)} câu, {len(gal)} ảnh, chỉ Stage 1. Số câu viết lại trung bình: {np.mean([len(Q[q[0]]['rw']) for q in qs]):.2f}")
    print(f"{'':24s}" + "".join(f"R@{k:<8d}" for k in K)); res = {"n": len(qs), "gallery": len(gal), "recall": {}, "diff": {}}
    for m, name in enumerate(["Chỉ câu gốc", "+ 1 câu", "+ 2 câu", "+ tối đa 3 câu (demo)"]):
        v = [float((ranks[m] < k).mean() * 100) for k in K]; res["recall"][m] = v; print(f"{name:24s}" + "".join(f"{x:<10.2f}" for x in v))
    print("\nChênh lệch (tối đa 3 câu − câu gốc), khoảng tin cậy 95%:")
    for k in K:
        d = ((ranks[3] < k).astype(float) - (ranks[0] < k)) * 100; lo, hi = np.percentile(d[B].mean(1), [2.5, 97.5]); res["diff"][k] = [float(d.mean()), float(lo), float(hi), int((d > 0).sum()), int((d < 0).sum())]
        print(f"R@{k:<3d} {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | tốt lên {(d > 0).sum()} câu, kém đi {(d < 0).sum()} câu")
    Path(a.out, "result.json").write_text(json.dumps(res, indent=1)); g = ranks[0] - ranks[3]; print("\nVí dụ ngẫu nhiên:")
    for i in rng.choice(len(qs), min(6, len(qs)), replace=False):
        print(f"- {qs[i][2]} -> {Q[qs[i][0]]['rw']} | hạng {ranks[0][i] + 1} -> {ranks[3][i] + 1}")


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{x}", required=x in ("cirr", "lora", "out"), default="") for x in ("cirr", "lora", "delta", "out")]
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--shard", type=int, default=-1); ap.add_argument("--nshard", type=int, default=1); a = ap.parse_args()
    if a.shard >= 0:
        return worker(a)
    import torch
    n = max(1, torch.cuda.device_count()); Path(a.out).mkdir(parents=True, exist_ok=True)
    P = [subprocess.Popen([sys.executable, "-u", __file__, *sys.argv[1:], "--shard", str(s), "--nshard", str(n)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))) for s in range(n)]
    codes = [p.wait() for p in P]; assert not any(codes), f"Worker lỗi: {codes}"
    report(a)


if __name__ == "__main__":
    main()
