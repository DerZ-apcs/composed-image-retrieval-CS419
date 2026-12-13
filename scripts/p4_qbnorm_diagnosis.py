"""Chẩn đoán vì sao QB-Norm làm kết quả tệ đi.

Giả thuyết kiểm tra (mỗi member, CIRR dev):
  1. Sai thang tau: eval_ensemble áp QB-Norm trên điểm đã Z-score theo hàng (std = 1), nhưng tau 10/20/50 vốn dành cho
     cosine thô (std ~0.05). Với Z-score, prior tau lớn ~ max trên bank, dao động giữa các ảnh gallery lớn hơn nhiều khoảng
     cách top-1/top-2 của query -> phá xếp hạng.  => so sánh "độ rộng prior" với "khoảng cách top1-top2".
  2. Cột của bank lệch với cột gallery: tương quan giữa trung bình cột của bank và của dev (hubness) phải dương mạnh.
  3. Quét tau nhỏ trên Z-score, quét beta (trọng số prior), và QB-Norm kiểu gốc trên cosine thô.

Ví dụ:
    python scripts/p4_qbnorm_diagnosis.py --cirr-root data/cirr --members p4=... p3=... gme=... --out-dir outputs/p4_final_report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cir.data import load_cirr_layout
from cir.eval.outputs import MemberOutputs
from cir.fusion.score_fusion import (
    align_columns, align_matrix, mask_columns, metrics_from_ranks, qbnorm_prior, subset_ranks, target_ranks, zscore_rows,
)

Z_TAUS = [0.25, 0.5, 1, 2, 3, 5, 10, 20]
RAW_TAUS = [5, 10, 20, 50]


def prior_gap_ratio(z: np.ndarray, zbank: np.ndarray, tau: float) -> dict[str, float]:
    """Độ rộng (p95-p5) của prior so với trung vị khoảng cách top1-top2 của điểm query: >>1 nghĩa là prior lấn át tín hiệu."""
    top2 = np.partition(z, -2, axis=1)[:, -2:]
    gap = float(np.median(top2[:, 1] - top2[:, 0]))
    prior = qbnorm_prior(zbank, tau)
    spread = float(np.percentile(prior, 95) - np.percentile(prior, 5))
    return {"median_top1_top2_gap": gap, "prior_spread_p95_p5": spread, "ratio": spread / max(gap, 1e-9)}


def hubness_corr(sims: np.ndarray, bank: np.ndarray) -> float:
    a, b = sims.mean(axis=0), bank.mean(axis=0)
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser(description="QB-Norm diagnosis on CIRR dev.")
    p.add_argument("--cirr-root", default="data/cirr")
    p.add_argument("--members", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    members = dict(x.split("=", 1) for x in args.members)
    lay = load_cirr_layout(args.cirr_root, "val")
    q_order, g_order = lay["query_ids"], lay["gallery_ids"]
    ref_cols, tgt, sub = lay["ref_cols"], lay["target_cols"], lay["subset_cols"]

    def avg(scores: np.ndarray) -> float:
        s = mask_columns(scores, ref_cols)
        return float(metrics_from_ranks(target_ranks(s, tgt), subset_ranks(s, tgt, sub))["Avg"])

    report: dict = {}
    for name, d in members.items():
        m = MemberOutputs(name, d)
        sims, qids, gids, bank = m.cirr_split("cirr_dev")
        sims = align_matrix(sims, qids, gids, q_order, g_order)
        r: dict = {"has_bank": bank is not None}
        z = zscore_rows(sims)
        r["baseline_avg"] = avg(z)
        if bank is None:
            report[name] = r
            print(f"[{name}] không có bank, bỏ qua QB-Norm")
            continue
        bank = align_columns(bank, gids, g_order)
        zb = zscore_rows(bank)
        r["bank_shape"] = list(bank.shape)
        r["hubness_corr"] = hubness_corr(z, zb)
        r["scale_diag"] = {str(t): prior_gap_ratio(z, zb, t) for t in (0.5, 2, 10, 20)}
        r["z_scale"] = {str(t): avg(z - qbnorm_prior(zb, t)[None, :]) for t in Z_TAUS}
        r["z_scale_beta"] = {f"tau{t}_beta{b}": avg(z - b * qbnorm_prior(zb, t)[None, :]) for t in (1, 3) for b in (0.25, 0.5)}
        r["raw_cosine_scale"] = {str(t): avg(np.asarray(sims) - qbnorm_prior(np.asarray(bank), t)[None, :]) for t in RAW_TAUS}
        base = r["baseline_avg"]
        best_z = max(r["z_scale"].items(), key=lambda kv: kv[1])
        best_raw = max(r["raw_cosine_scale"].items(), key=lambda kv: kv[1])
        r["best_z_tau"], r["best_raw_tau"] = best_z[0], best_raw[0]
        r["helps"] = bool(max(best_z[1], best_raw[1]) > base + 0.001)
        report[name] = r
        print(f"[{name}] bank {bank.shape} hubness_corr={r['hubness_corr']:.3f} baseline Avg={100 * base:.2f}")
        for t, v in r["scale_diag"].items():
            print(f"    tau {t:>4} (Z-score): prior rộng/khoảng top1-top2 = {v['ratio']:.1f}x")
        print("    Z-score  :", "  ".join(f"tau{t}={100 * v:.2f}" for t, v in r["z_scale"].items()))
        print("    beta     :", "  ".join(f"{k}={100 * v:.2f}" for k, v in r["z_scale_beta"].items()))
        print("    cosine thô:", "  ".join(f"tau{t}={100 * v:.2f}" for t, v in r["raw_cosine_scale"].items()))

    causes = []
    for n, r in report.items():
        if not r.get("has_bank"):
            continue
        if r["hubness_corr"] < 0.3:
            causes.append(f"{n}: tương quan hubness {r['hubness_corr']:.2f} thấp -> cột bank có thể lệch gallery")
        if r["scale_diag"]["10"]["ratio"] > 3:
            causes.append(f"{n}: tau 10 trên Z-score khiến prior rộng gấp {r['scale_diag']['10']['ratio']:.0f}x khoảng top1-top2 -> sai thang tau")
        if not r["helps"]:
            causes.append(f"{n}: không cấu hình QB-Norm nào cải thiện so với baseline")
    report["_summary"] = {"causes": causes,
                          "suggested_z_taus": sorted({float(t) for r in report.values() if isinstance(r, dict) and r.get("helps")
                                                      for t, v in r.get("z_scale", {}).items() if v > r["baseline_avg"] + 0.001})}
    print("\n== Kết luận ==")
    print("\n".join(causes) or "Không phát hiện nguyên nhân rõ ràng")
    print("tau Z-score có ích:", report["_summary"]["suggested_z_taus"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "qbnorm_diagnosis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("->", out / "qbnorm_diagnosis.json")


if __name__ == "__main__":
    main()
