"""Kiểm tra output của các member trước khi ensemble.

CIRR dev: tính lại R@1/R@5/Rsub@1/Avg từ ``sim_cirr_dev.npy`` + id, rồi so với ``metrics_dev.json`` mà chính member tự báo.
Hai giả thuyết về thứ tự hàng/cột của ma trận sim:
  ids    : đúng như file id của member (align_matrix theo id)
  canon  : ma trận đã ở đúng thứ tự chuẩn của CIRR dev (bỏ qua file id)
Verdict: ok | ids_wrong_canonical_matches | mismatch | no_claim.

PinPoint: shape, NaN, độ dài id, id có trùng giữa các member không, và phép thử "ảnh reference của query xếp hạng bao nhiêu"
(embedding đúng id thì ảnh reference thường nằm rất cao; id lệch thì hạng ~ngẫu nhiên).

Ví dụ:
    python scripts/p4_check_members.py --cirr-root data/cirr --pinpoint-root data/pinpoint \
        --members p4=... p3=... gme=... --out-dir outputs/p4_final_report
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from cir.data import load_cirr_layout
from cir.eval.outputs import MemberOutputs
from cir.fusion.score_fusion import align_matrix, canonical_id, cirr_metrics, mask_columns

TOL = 0.01  # 1 điểm phần trăm


def normalize_key(k: str) -> str | None:
    s = str(k).lower().replace(" ", "")
    s = s.replace("recall_subset", "rsub").replace("recallsubset", "rsub").replace("recall_sub", "rsub")
    s = s.replace("recall", "r")
    m = re.fullmatch(r"(rsub|r)[@_]?(?:at_)?(\d+)", s)
    if m:
        return f"{'Rsub' if m.group(1) == 'rsub' else 'R'}@{m.group(2)}"
    if s in ("avg", "average", "mean"):
        return "Avg"
    return None


def claimed_metrics(member_dir: str | Path) -> dict[str, float] | None:
    """Metrics mà member tự báo trong metrics_dev.json, chuẩn hoá về tên R@K / Rsub@K / Avg và thang 0-1."""
    f = Path(member_dir) / "metrics_dev.json"
    if not f.exists():
        return None

    def walk(o):
        if isinstance(o, dict):
            if any(normalize_key(k) for k in o if isinstance(o[k], (int, float))):
                return o
            for v in o.values():
                r = walk(v)
                if r:
                    return r
        return None

    node = walk(json.loads(f.read_text()))
    if not node:
        return None
    out = {normalize_key(k): float(v) for k, v in node.items() if isinstance(v, (int, float)) and normalize_key(k)}
    scale = 100.0 if max(out.values(), default=0) > 1.0 else 1.0
    return {k: v / scale for k, v in out.items()}


def eval_dev(sims: np.ndarray, lay: dict) -> dict[str, float]:
    return cirr_metrics(mask_columns(sims, lay["ref_cols"]), lay["target_cols"], lay["subset_cols"])


def pick_key(claimed: dict, ours: dict) -> str | None:
    for k in ("Avg", "R@5", "R@1"):
        if k in claimed and k in ours:
            return k
    return None


def verdict_for(claimed: dict | None, ids_m: dict | None, canon_m: dict | None) -> str:
    if claimed is None:
        return "no_claim"
    for label, m in (("ids", ids_m), ("canon", canon_m)):
        if m is None:
            continue
        k = pick_key(claimed, m)
        if k and abs(claimed[k] - m[k]) <= TOL:
            return "ok" if label == "ids" else "ids_wrong_canonical_matches"
    return "mismatch"


def norm_q(x: str) -> str:
    digits = "".join(ch for ch in canonical_id(x) if ch.isdigit())
    return digits.zfill(5) if digits else canonical_id(x)


def check_cirr(name: str, d: str, lay: dict) -> dict:
    res: dict = {"dir": str(d)}
    m = MemberOutputs(name, d)
    sims, qids, gids, _ = m.cirr_split("cirr_dev")
    res["sim_shape"] = list(sims.shape)
    q_order, g_order = lay["query_ids"], lay["gallery_ids"]
    res["query_order_equal_frac"] = float(np.mean([canonical_id(a) == canonical_id(b) for a, b in zip(qids, q_order)])) \
        if len(qids) == len(q_order) else None
    res["gallery_order_equal_frac"] = float(np.mean([canonical_id(a) == canonical_id(b) for a, b in zip(gids, g_order)])) \
        if len(gids) == len(g_order) else None
    ids_m = canon_m = None
    try:
        ids_m = eval_dev(align_matrix(sims, qids, gids, q_order, g_order), lay)
    except Exception as e:  # id thiếu / không khớp tập
        res["ids_error"] = str(e)[:200]
    if sims.shape == (len(q_order), len(g_order)):
        canon_m = eval_dev(np.asarray(sims, dtype=np.float32), lay)
    claimed = claimed_metrics(d)
    res.update({"claimed": claimed, "recomputed_ids": ids_m, "recomputed_canonical": canon_m,
                "verdict": verdict_for(claimed, ids_m, canon_m)})
    return res


def check_pinpoint(members: dict[str, str], pinpoint_root: str | None, n_probe: int = 1500) -> dict:
    refs: dict[str, list[str]] = {}
    if pinpoint_root:
        from cir.data import load_pinpoint_queries
        refs = {norm_q(q.query_id): [canonical_id(r) for r in q.reference_ids] for q in load_pinpoint_queries(pinpoint_root)}
    out: dict = {}
    first_q = first_g = None
    for name, d in members.items():
        if not (Path(d) / "query_embs_pinpoint.npy").exists():
            out[name] = {"has_pinpoint": False}
            continue
        try:
            qe, ge, qids, gids, bank = MemberOutputs(name, d).pinpoint()
        except Exception as e:
            out[name] = {"has_pinpoint": True, "error": str(e)[:300]}
            continue
        r: dict = {"has_pinpoint": True, "query_shape": list(qe.shape), "gallery_shape": list(ge.shape),
                   "bank_shape": list(bank.shape) if bank is not None else None,
                   "nan": bool(np.isnan(qe).any() or np.isnan(ge[:20000]).any()),
                   "gallery_norm_mean": float(np.linalg.norm(ge[:5000], axis=1).mean())}
        qn, gn = [norm_q(x) for x in qids], [canonical_id(x) for x in gids]
        if first_q is None:
            first_q, first_g = qn, gn
        r["query_ids_same_set_as_first"] = set(qn) == set(first_q)
        r["query_ids_same_order_as_first"] = qn == first_q
        r["gallery_ids_same_set_as_first"] = set(gn) == set(first_g)
        r["gallery_ids_same_order_as_first"] = gn == first_g
        if refs:
            pos = {g: i for i, g in enumerate(gn)}
            rng = np.random.default_rng(0)
            idx = rng.permutation(len(qn))[:n_probe]
            ranks = []
            for s in range(0, len(idx), 250):
                chunk = idx[s:s + 250]
                sims = qe[chunk] @ ge.T
                for row, qi in zip(sims, chunk):
                    cols = [pos[x] for x in refs.get(qn[qi], []) if x in pos]
                    if cols:
                        ranks.append(int((row > row[cols[0]]).sum()))
            if ranks:
                ranks = np.array(ranks)
                r["reference_rank"] = {"n": int(len(ranks)), "median": float(np.median(ranks)),
                                       "top10_rate": float((ranks < 10).mean()), "gallery": int(len(gn)),
                                       "random_median": len(gn) / 2}
            else:
                r["reference_rank"] = "không ghép được query_id với file queries của PinPoint"
        out[name] = r
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Check members' CIRR/PinPoint outputs.")
    p.add_argument("--cirr-root", default="data/cirr")
    p.add_argument("--pinpoint-root", default=None)
    p.add_argument("--members", nargs="+", required=True, help="name=dir ...")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--skip-pinpoint", action="store_true", help="chỉ kiểm tra CIRR (nhanh)")
    args = p.parse_args()
    members = dict(x.split("=", 1) for x in args.members)
    lay = load_cirr_layout(args.cirr_root, "val")
    report: dict = {"cirr_dev": {}, "pinpoint": {}}
    for name, d in members.items():
        try:
            report["cirr_dev"][name] = check_cirr(name, d, lay)
        except Exception as e:
            report["cirr_dev"][name] = {"dir": d, "verdict": "error", "error": str(e)[:300]}
    report["pinpoint"] = {} if args.skip_pinpoint else check_pinpoint(members, args.pinpoint_root)

    print("== CIRR dev: tính lại vs tự báo (thang %) ==")
    for n, r in report["cirr_dev"].items():
        def f(m):
            return "-" if not m else " ".join(f"{k}={100 * m[k]:.2f}" for k in ("R@1", "R@5", "Rsub@1", "Avg") if k in m)
        print(f"[{n}] verdict={r['verdict']}")
        print(f"    tự báo    : {f(r.get('claimed'))}")
        print(f"    theo id   : {f(r.get('recomputed_ids'))}" + (f"  ({r['ids_error']})" if r.get("ids_error") else ""))
        print(f"    thứ tự chuẩn: {f(r.get('recomputed_canonical'))}")
        print(f"    id trùng thứ tự CIRR: query {r.get('query_order_equal_frac')}, gallery {r.get('gallery_order_equal_frac')}")
    print("\n== PinPoint ==")
    for n, r in report["pinpoint"].items():
        print(f"[{n}]", json.dumps(r, ensure_ascii=False))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = "members_check_cirr.json" if args.skip_pinpoint else "members_check.json"
    (out / name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("->", out / name)


if __name__ == "__main__":
    main()
