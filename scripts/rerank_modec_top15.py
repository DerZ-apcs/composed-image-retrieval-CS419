"""Stage-2 Reranking on Mode C Top-K candidates using fine-tuned Qwen2-VL-2B LoRA.

Reads a Stage-1 Codabench submission.csv (e.g. Mode C), scores the Top-K candidates
for each query with Qwen2VLCIRReranker(lora_checkpoint=...), blends Stage-1 rank/score
with Stage-2 P(Yes|Yes,No) logits, and exports a validated Codabench submission.zip.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cir.data import load_cirr_corpus, load_codabench_phase
from cir.eval import evaluate_predictions, validate_codabench_zip
from cir.rerank.qwen2vl_reranker import Qwen2VLCIRReranker


def _zscore(x: np.ndarray) -> np.ndarray:
    if len(x) <= 1:
        return np.zeros_like(x, dtype=np.float32)
    mu = float(np.mean(x))
    std = float(np.std(x))
    if std < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mu) / std).astype(np.float32)


def _load_stage1_rankings(submission_csv: Path) -> dict[str, list[str]]:
    rankings: dict[str, list[str]] = {}
    with submission_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rankings[row["input_id"]] = json.loads(row["image_ids"])
    return rankings


def _export_zip(
    rankings: dict[str, list[str]],
    input_ids: list[str],
    out_csv: Path,
    out_zip: Path,
) -> None:
    import zipfile

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input_id", "image_ids"])
        for qid in input_ids:
            writer.writerow([qid, json.dumps(rankings[qid][:50])])

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname="submission.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank Stage-1 Top-K candidates with Qwen2-VL-2B LoRA.")
    parser.add_argument("--submission-csv", default="artifacts/codabench_fusion/submission_modeC_3arch_3p81B.csv")
    parser.add_argument("--public-dir", default="public-inputs")
    parser.add_argument("--cirr-root", default="data/cirr")
    parser.add_argument("--split", default="val", choices=["val", "test1"])
    parser.add_argument("--base-model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--lora-checkpoint", default="artifacts/qwen2vl_reranker_lora")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--gamma", type=float, default=0.35, help="Weight on Stage-1 Z-score (1-gamma on Reranker)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-image-tokens", type=int, default=64)
    parser.add_argument("--max-image-tokens", type=int, default=160)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="artifacts/codabench_rerank")
    args = parser.parse_args()

    public_dir = Path(args.public_dir)
    queries, gallery_ids, gt_map = load_codabench_phase(public_dir)
    cirr_catalog = load_cirr_corpus(args.cirr_root, split=args.split)
    stage1_rankings = _load_stage1_rankings(Path(args.submission_csv))

    reranker = Qwen2VLCIRReranker(
        model_name=args.base_model,
        device=args.device,
        dtype="bfloat16" if args.device == "cuda" else "float32",
        batch_size=args.batch_size,
        min_image_tokens=args.min_image_tokens,
        max_image_tokens=args.max_image_tokens,
        load_in_4bit=args.load_in_4bit,
        lora_checkpoint=args.lora_checkpoint,
    ).load()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_q = len(queries)
    k = int(args.top_k)
    rerank_scores = np.zeros((n_q, k), dtype=np.float32)

    t0 = perf_counter()
    for i, q in enumerate(queries):
        cands = stage1_rankings[q.query_id][:k]
        ref_paths = [cirr_catalog.get_path(r) for r in q.reference_ids]
        cand_paths = [cirr_catalog.get_path(c) for c in cands]
        # Stage-1 proxy scores: linearly decreasing in rank for Z-score blending
        s1_proxy = np.linspace(1.0, 0.0, num=len(cands), dtype=np.float32)
        res = reranker.rerank(
            reference_paths=ref_paths,
            modification_text=q.modification_text,
            candidate_ids=cands,
            candidate_paths=cand_paths,
            stage1_scores=s1_proxy.tolist(),
        )
        score_by_id = {c.image_id: c.rerank_score for c in res.candidates}
        rerank_scores[i, : len(cands)] = [score_by_id[c] for c in cands]

        if (i + 1) % 200 == 0 or (i + 1) == n_q:
            elapsed = perf_counter() - t0
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (n_q - i - 1) / max(rate, 1e-6)
            print(f"[{i + 1}/{n_q}] {rate:.2f} q/s | elapsed={elapsed:.1f}s | ETA={eta:.1f}s")

    np.save(out_dir / f"rerank_scores_top{k}.npy", rerank_scores)

    # Blend Stage-1 rank proxy + Stage-2 rerank logits
    final_rankings: dict[str, list[str]] = {}
    for i, q in enumerate(queries):
        full_cands = stage1_rankings[q.query_id]
        head = full_cands[:k]
        tail = full_cands[k:]
        s1_z = _zscore(np.linspace(1.0, 0.0, num=len(head), dtype=np.float32))
        s2_z = _zscore(rerank_scores[i, : len(head)])
        blended = args.gamma * s1_z + (1.0 - args.gamma) * s2_z
        order = np.argsort(-blended)
        final_rankings[q.query_id] = [head[idx] for idx in order] + tail

    out_csv = out_dir / "submission.csv"
    out_zip = out_dir / "submission_reranked.zip"
    _export_zip(final_rankings, [q.query_id for q in queries], out_csv, out_zip)
    validate_codabench_zip(out_zip, queries_csv=public_dir / "queries.csv", images_csv=public_dir / "images.csv")
    print(f"Validated submission -> {out_zip}")

    if gt_map:
        ranked_lists = [final_rankings[q.query_id] for q in queries]
        gt_lists = [gt_map[q.query_id] for q in queries]
        metrics = evaluate_predictions(ranked_lists, gt_lists, ks=(1, 5, 10, 25, 50))
        print("\n=== Stage-2 Reranked Metrics ===")
        for m_name, val in sorted(metrics.items()):
            print(f"  {m_name}: {val:.6f}")


if __name__ == "__main__":
    main()
