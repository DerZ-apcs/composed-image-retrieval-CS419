"""Quy tắc 4 cho cả hệ thống: tổng hợp từ profile của từng thành phần (VRAM, ms/query, precision, tham số, dung lượng).

Không chạy lại model: đọc profile.json / profile_p3.json / efficiency_p3.json / rerank_config.json sẵn có. Giá trị là
"tổng hợp", không phải đo end-to-end một lần; báo cáo ghi rõ điều đó. Thành phần nào không đọc được sẽ được đánh dấu "?"
và tổng tham số được ghi là chưa đầy đủ.

    python scripts/p4_system_report.py --component p4=DIR --component gme=DIR --component p3=DIR \
        --rerank DIR_rerank --out-dir report/
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LIMIT = 4_000_000_000


def flatten(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flatten(v, f"{prefix}{k}.")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield prefix[:-1].lower(), float(o)
    elif isinstance(o, str):
        yield prefix[:-1].lower(), o


def first(flat: dict, pattern: str, numeric=True):
    rx = re.compile(pattern)
    for k, v in flat.items():
        if rx.search(k) and (isinstance(v, float) if numeric else isinstance(v, str)):
            return k, v
    return None, None


def extract(flat: dict) -> dict:
    out: dict = {}
    k, v = first(flat, r"params_total_p4|parameter_counts\.total|params_total|total_params|num_params|n_params")
    if v is None:
        k, v = first(flat, r"params_b")
        if v is not None:
            v *= 1e9
    out["params"] = v
    k, v = first(flat, r"peak_vram")
    if v is not None and re.search(r"(_gb|gb)$", k):
        v *= 1024
    out["vram_mb"] = v
    _, out["ms_per_query"] = first(flat, r"avg_latency_ms|ms_per_query|latency_ms|ms_query")
    _, out["precision"] = first(flat, r"precision|dtype", numeric=False)
    k, v = first(flat, r"checkpoint_size|ckpt_size|size_mb")
    out["checkpoint_mb"] = v
    return out


def load_component(d: Path, files: list[str]) -> dict:
    flat: dict = {}
    for f in files:
        p = d / f
        if p.exists():
            flat.update(dict(flatten(json.loads(p.read_text()))))
    return flat


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--component", action="append", required=True, help="name=outputs_dir (đọc profile*.json, efficiency*.json)")
    p.add_argument("--rerank", default=None, help="thư mục rerank (rerank_config.json) cho tầng BLIP-ITM")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    rows = []
    for item in args.component:
        name, d = item.split("=", 1)
        flat = load_component(Path(d), ["profile.json", "profile_p3.json", "efficiency_p3.json"])
        rows.append({"name": name, "dir": d, "files_found": bool(flat), **extract(flat)})
    if args.rerank:
        rc = Path(args.rerank) / "rerank_config.json"
        flat = dict(flatten(json.loads(rc.read_text()).get("profile", {}))) if rc.exists() else {}
        rows.append({"name": "blip_itm", "dir": args.rerank, "files_found": bool(flat), **extract(flat)})

    known = [r["params"] for r in rows if r["params"]]
    complete = all(r["params"] for r in rows)
    total_params = sum(known)
    vrams = [r["vram_mb"] for r in rows if r["vram_mb"]]
    lat = [r["ms_per_query"] for r in rows if r["ms_per_query"]]

    def fmt(x, f):
        return "?" if x is None else f.format(x)

    lines = ["| Thành phần | Tham số | Peak VRAM (MB) | ms/query | Precision | Checkpoint (MB) |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {fmt(r['params'] and r['params'] / 1e9, '{:.3f}B')} | {fmt(r['vram_mb'], '{:.0f}')} | "
                     f"{fmt(r['ms_per_query'], '{:.1f}')} | {r['precision'] or '?'} | {fmt(r['checkpoint_mb'], '{:.1f}')} |")
    summary = {
        "total_params": total_params, "params_complete": complete, "within_4B": total_params <= LIMIT,
        "peak_vram_mb_sequential_max": max(vrams) if vrams else None,
        "peak_vram_mb_if_all_resident": sum(vrams) if vrams else None,
        "ms_per_query_sum": sum(lat) if lat else None,
    }
    md = ["# Quy tắc 4 (hệ thống)", "", *lines, "",
          f"- Tổng tham số: **{total_params / 1e9:.3f}B** ({'đủ' if complete else 'THIẾU thành phần, số này chưa đầy đủ'}); "
          f"giới hạn 4B: **{'đạt' if summary['within_4B'] else 'VƯỢT'}**",
          f"- Peak VRAM: {fmt(summary['peak_vram_mb_sequential_max'], '{:.0f}')} MB nếu nạp lần lượt từng model; "
          f"{fmt(summary['peak_vram_mb_if_all_resident'], '{:.0f}')} MB nếu nạp đồng thời",
          f"- Độ trễ cộng dồn các thành phần: {fmt(summary['ms_per_query_sum'], '{:.1f}')} ms/query",
          "", "Lưu ý: số tổng hợp từ profile từng thành phần (đo riêng, phần cứng Colab L4), không phải một lần đo end-to-end."]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "system_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "system_report.json").write_text(json.dumps({"components": rows, "summary": summary}, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
