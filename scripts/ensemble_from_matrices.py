"""Z-score ensemble of P1 (GME-Qwen2-VL-2B) + BGE-VL-large + SigLIP2 Hard-Neg Combiner.

Total parameters: 2.21B + 0.43B + 0.92B = 3.56B <= 4.0B CS419 limit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cir.data import load_cirr_queries, load_codabench_phase
from cir.eval import evaluate_predictions, export_codabench_submission
from cir.index import NumpyIndex
from cir.pipeline import CIRPipeline, build_pipeline_from_config, load_config


def masked_row_zscore(mat: np.ndarray, mask_threshold: float = -1e8) -> np.ndarray:
    """Compute per-row Z-score ignoring masked entries (< mask_threshold)."""
    valid = mat >= mask_threshold
    counts = np.maximum(valid.sum(axis=1, keepdims=True), 1)
    safe = np.where(valid, mat, 0.0)
    mean = safe.sum(axis=1, keepdims=True) / counts
    var = np.where(valid, (safe - mean) ** 2, 0.0).sum(axis=1, keepdims=True) / counts
    std = np.sqrt(var)
    std = np.where(std > 1e-8, std, 1.0)
    z = (mat - mean) / std
    return np.where(valid, z, 0.0).astype(np.float32)


def compute_pipe_z_matrix(
    config_path: str,
    index_dir: str,
    hubness_weight: float,
    queries,
    catalog,
) -> np.ndarray:
    cfg = load_config(config_path)
    idx = NumpyIndex.load(index_dir, hubness_weight=hubness_weight)
    assert idx.image_ids == catalog.image_ids, f"Gallery order mismatch in {index_dir}"
    pipe = build_pipeline_from_config(cfg, idx, load_models=True)
    assert isinstance(pipe, CIRPipeline)

    rows = []
    for q in queries:
        q_vec = pipe.compose_query(q, catalog=catalog)
        rows.append(idx.score_all(q_vec))
    mat = np.stack(rows, axis=0).astype(np.float32)
    return masked_row_zscore(mat)


def score_matrix(
    sim_mat: np.ndarray,
    ref_rows: list[list[int]],
    gallery_ids: list[str],
    query_ids: list[str],
    gt: dict[str, list[str]],
    subset_indices: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Rank top-50 (excluding reference_ids) and compute CS419 metrics."""
    work = sim_mat if subset_indices is None else sim_mat[subset_indices]
    qids = query_ids if subset_indices is None else [query_ids[int(i)] for i in subset_indices]
    r_lists = ref_rows if subset_indices is None else [ref_rows[int(i)] for i in subset_indices]

    preds: dict[str, list[str]] = {}
    for qi, (qid, r_idxs) in enumerate(zip(qids, r_lists)):
        row = work[qi].copy()
        for r in r_idxs:
            row[r] = -np.inf
        cand = np.argpartition(-row, 49)[:50]
        order = np.lexsort((cand, -row[cand]))
        top50 = cand[order]
        preds[qid] = [gallery_ids[int(c)] for c in top50]

    sub_gt = {qid: gt[qid] for qid in qids}
    metrics = evaluate_predictions(preds, sub_gt)
    # Approximate Codabench overall_score (~0.7 * mean(mAP@K) + 0.3 * mean(Recall@K))
    maps = [metrics[f"mAP@{k}"] for k in (1, 5, 10, 25, 50)]
    recs = [metrics[f"Recall@{k}"] for k in (1, 5, 10, 25, 50)]
    metrics["overall_approx"] = 0.7 * (sum(maps) / len(maps)) + 0.3 * (sum(recs) / len(recs))
    return metrics, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Z-score ensemble + 2-fold CV grid search.")
    parser.add_argument("--p1-sim", default="artifacts/p1_outputs/sim_p1_dev.npy")
    parser.add_argument("--p1-ids", default="artifacts/p1_outputs/cirr_dev_ids.json")
    parser.add_argument("--phase-dir", default="public-inputs")
    parser.add_argument("--cirr-root", default="data/cirr")
    parser.add_argument("--cache-dir", default="artifacts/p1_outputs")
    parser.add_argument("--step", type=float, default=0.1)
    parser.add_argument("--output-dir", default="artifacts/codabench")
    parser.add_argument("--zip-name", default="submission_phase2_ensemble.zip")
    args = parser.parse_args()

    catalog, coda_queries = load_codabench_phase(args.phase_dir, images_root=args.cirr_root)
    coda_qids = [q.query_id for q in coda_queries]
    gallery_ids = catalog.image_ids
    id_to_col = {gid: i for i, gid in enumerate(gallery_ids)}
    ref_rows = [[id_to_col[r] for r in q.reference_ids if r in id_to_col] for q in coda_queries]

    # Ground truth aligned to cirr:val:q:...
    cirr_val_qs = load_cirr_queries(args.cirr_root, split="val")
    gt = {
        f"cirr:val:q:{q.query_id}": [f"cirr:img:{t}" for t in q.target_ids]
        for q in cirr_val_qs
    }

    # 1. Align P1 matrix (rows: cirr_val_qs -> coda_queries; cols: cirr_dev_ids -> gallery_ids)
    p1_raw = np.load(args.p1_sim)
    p1_col_ids = [f"cirr:img:{s}" for s in json.loads(Path(args.p1_ids).read_text(encoding="utf-8"))]
    p1_col_map = {gid: i for i, gid in enumerate(p1_col_ids)}
    col_perm = np.array([p1_col_map[gid] for gid in gallery_ids], dtype=np.int64)

    p1_row_ids = [f"cirr:val:q:{q.query_id}" for q in cirr_val_qs]
    p1_row_map = {qid: i for i, qid in enumerate(p1_row_ids)}
    row_perm = np.array([p1_row_map[qid] for qid in coda_qids], dtype=np.int64)

    p1_aligned = p1_raw[row_perm][:, col_perm]
    z_p1 = masked_row_zscore(p1_aligned, mask_threshold=-1e8)
    print(f"Aligned P1 Z-matrix: {z_p1.shape}")

    # 2. Compute or load cached Z-matrices for BGE-VL and SigLIP2 Combiner
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    bge_cache = cache_dir / "z_bge.npy"
    sig_cache = cache_dir / "z_siglip2.npy"

    if bge_cache.exists():
        z_bge = np.load(bge_cache)
    else:
        z_bge = compute_pipe_z_matrix(
            "configs/bge_vl.yaml", "artifacts/codabench/index_m0", 0.45, coda_queries, catalog
        )
        np.save(bge_cache, z_bge)

    if sig_cache.exists():
        z_sig = np.load(sig_cache)
    else:
        z_sig = compute_pipe_z_matrix(
            "configs/combiner_hn.yaml", "artifacts/codabench/index_m2", 0.35, coda_queries, catalog
        )
        np.save(sig_cache, z_sig)

    # Print individual branch scores
    for name, zm in [("P1 (GME-2B)", z_p1), ("BGE-VL + QB-Norm", z_bge), ("SigLIP2 Combiner", z_sig)]:
        m, _ = score_matrix(zm, ref_rows, gallery_ids, coda_qids, gt)
        print(
            f"  [{name}] R@1={m['Recall@1']:.4f} R@5={m['Recall@5']:.4f} "
            f"R@10={m['Recall@10']:.4f} mAP@10={m['mAP@10']:.4f} overall~={m['overall_approx']:.4f}"
        )

    # 3. 2-fold CV coarse grid search (fix w_p1 = 1.0, vary w_bge and w_sig)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(coda_qids))
    mid = len(perm) // 2
    folds = [(perm[:mid], perm[mid:]), (perm[mid:], perm[:mid])]

    grid_vals = np.round(np.arange(0.1, 1.05, args.step), 2).tolist()
    best_per_fold = []
    for f_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        best_tr_score = -1.0
        best_w = (1.0, 0.5, 0.3)
        for wb in grid_vals:
            for ws in grid_vals:
                ens = z_p1 + wb * z_bge + ws * z_sig
                m_tr, _ = score_matrix(ens, ref_rows, gallery_ids, coda_qids, gt, subset_indices=tr_idx)
                if m_tr["overall_approx"] > best_tr_score:
                    best_tr_score = m_tr["overall_approx"]
                    best_w = (1.0, wb, ws)
        ens_best = z_p1 + best_w[1] * z_bge + best_w[2] * z_sig
        m_va, _ = score_matrix(ens_best, ref_rows, gallery_ids, coda_qids, gt, subset_indices=va_idx)
        best_per_fold.append((best_w, m_va))
        print(
            f"  Fold {f_idx}: best_w={best_w} -> Held-out R@1={m_va['Recall@1']:.4f} "
            f"R@5={m_va['Recall@5']:.4f} R@10={m_va['Recall@10']:.4f} overall~={m_va['overall_approx']:.4f}"
        )

    avg_wb = round(sum(w[1] for w, _ in best_per_fold) / 2.0, 2)
    avg_ws = round(sum(w[2] for w, _ in best_per_fold) / 2.0, 2)
    final_w = (1.0, avg_wb, avg_ws)
    final_ens = z_p1 + avg_wb * z_bge + avg_ws * z_sig
    m_full, preds_full = score_matrix(final_ens, ref_rows, gallery_ids, coda_qids, gt)

    print(f"\n=== FINAL ENSEMBLE (weights={final_w}, total_params=3.56B <= 4.0B) ===")
    for k, v in m_full.items():
        print(f"  {k}: {v:.6f}")

    out_dir = Path(args.output_dir)
    csv_p, zip_p = export_codabench_submission(
        predictions=preds_full,
        query_order=coda_qids,
        csv_path=out_dir / "submission.csv",
        zip_path=out_dir / args.zip_name,
        allowed_gallery_ids=gallery_ids,
        top_k=50,
    )
    print(f"\nValidated & exported -> {zip_p} (CSV: {csv_p})")


if __name__ == "__main__":
    main()
