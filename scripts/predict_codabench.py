"""Build gallery index (if needed) and generate Codabench submission.csv + submission.zip."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, UnidentifiedImageError

from cir.data import ImageCatalog, load_codabench_phase
from cir.eval import SystemProfiler, check_parameter_budget, export_codabench_submission
from cir.index import NumpyIndex, apply_inverted_softmax
from cir.pipeline import (
    CIRPipeline,
    build_encoder_from_config,
    build_pipeline_from_config,
    load_config,
)


def build_catalog_index(
    cfg: dict,
    catalog: ImageCatalog,
    out_dir: Path,
    batch_size: int = 32,
) -> NumpyIndex:
    """Encode all images in ``catalog`` (preserving exact ``catalog.image_ids``) and save."""
    if (out_dir / "embeddings.npy").exists() and (out_dir / "image_ids.json").exists():
        idx = NumpyIndex.load(out_dir)
        if idx.image_ids == catalog.image_ids:
            return idx

    encoder = build_encoder_from_config(cfg).load()
    t0 = perf_counter()
    kept_ids: list[str] = []
    vec_chunks: list[np.ndarray] = []
    norm_chunks: list[np.ndarray] = []
    batch_imgs: list[Image.Image] = []
    batch_ids: list[str] = []

    def _flush() -> None:
        if not batch_imgs:
            return
        enc = encoder.encode_images(batch_imgs)
        vec_chunks.append(enc.vecs)
        if hasattr(enc, "raw_norms"):
            norm_chunks.append(enc.raw_norms)
        kept_ids.extend(batch_ids)
        for im in batch_imgs:
            im.close()
        batch_imgs.clear()
        batch_ids.clear()

    total = len(catalog.image_ids)
    for i, img_id in enumerate(catalog.image_ids, start=1):
        try:
            batch_imgs.append(Image.open(catalog.get_path(img_id)).convert("RGB"))
            batch_ids.append(img_id)
        except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
            raise RuntimeError(f"Failed to read gallery image {img_id}: {exc}") from exc
        if len(batch_imgs) >= batch_size:
            _flush()
        if i % 1000 == 0 or i == total:
            _flush()
            print(f"  [{i}/{total}] encoded ({perf_counter() - t0:.1f}s)")

    _flush()
    mat = np.concatenate(vec_chunks, axis=0)
    raw_norms = np.concatenate(norm_chunks, axis=0) if norm_chunks else None
    index = NumpyIndex(mat=mat, image_ids=kept_ids, raw_norms=raw_norms)
    index.save(out_dir)
    return index


def attach_train_qbnorm(
    sub_cfg: dict,
    gallery_index_dir: Path,
    train_phase_dir: str | Path | None,
    images_root: str | Path,
    train_index_dir: Path | None = None,
    max_bank: int = 10000,
    temperature: float = 20.0,
) -> None:
    """Attach offline Train-QueryBank QB-Norm hubness_prior.npy if not already present."""
    prior_file = gallery_index_dir / "hubness_prior.npy"
    if prior_file.exists() or not train_phase_dir or not Path(train_phase_dir).exists():
        return

    train_cat, train_qs = load_codabench_phase(train_phase_dir, images_root=images_root)
    if max_bank > 0 and len(train_qs) > max_bank:
        rng = np.random.default_rng(42)
        pick = rng.choice(len(train_qs), size=max_bank, replace=False)
        train_qs = [train_qs[int(i)] for i in pick]

    t_idx = (
        NumpyIndex.load(train_index_dir)
        if train_index_dir and (train_index_dir / "embeddings.npy").exists()
        else NumpyIndex.load(gallery_index_dir)
    )
    pipe = build_pipeline_from_config(sub_cfg, t_idx, load_models=True)
    assert isinstance(pipe, CIRPipeline)
    q_vecs = np.stack([pipe.compose_query(q, catalog=train_cat) for q in train_qs], axis=0)
    gal_idx = NumpyIndex.load(gallery_index_dir)
    prior = apply_inverted_softmax(q_vecs, gal_idx.mat, temperature=temperature)
    np.save(prior_file, prior)
    print(f"  Attached QB-Norm hubness_prior.npy ({prior.shape}) -> {gallery_index_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Codabench submission.csv + ZIP.")
    parser.add_argument("--config", default="configs/ensemble.yaml")
    parser.add_argument("--phase-dir", default="public-inputs")
    parser.add_argument("--train-phase-dir", default="train-data")
    parser.add_argument("--images-root", default="data/cirr")
    parser.add_argument("--output-dir", default="artifacts/codabench")
    parser.add_argument("--zip-name", default="submission.zip")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    cfg = load_config(args.config)
    catalog, queries = load_codabench_phase(args.phase_dir, images_root=args.images_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure indexes exist for single or ensemble config with exact Codabench image_ids
    if "ensemble" in cfg and cfg["ensemble"]:
        patched_members = []
        for idx_m, member in enumerate(cfg["ensemble"]):
            sub_cfg = load_config(member["config"])
            m_idx_dir = Path(member.get("codabench_index_dir") or (out_dir / f"index_m{idx_m}"))
            build_catalog_index(sub_cfg, catalog, m_idx_dir, batch_size=args.batch_size)
            if float(member.get("hubness_weight", 0.0)) != 0.0:
                attach_train_qbnorm(
                    sub_cfg,
                    m_idx_dir,
                    train_phase_dir=args.train_phase_dir,
                    images_root=args.images_root,
                )
            patched = dict(member, index_dir=str(m_idx_dir))
            patched_members.append(patched)
        cfg = dict(cfg, ensemble=patched_members)
        index = None
    else:
        s_idx_dir = out_dir / "index_single"
        build_catalog_index(cfg, catalog, s_idx_dir, batch_size=args.batch_size)
        hub_w = float(cfg.get("retrieval", {}).get("hubness_weight", 0.0))
        if hub_w != 0.0:
            attach_train_qbnorm(
                cfg,
                s_idx_dir,
                train_phase_dir=args.train_phase_dir,
                images_root=args.images_root,
            )
        index = NumpyIndex.load(s_idx_dir, hubness_weight=hub_w)

    pipeline = build_pipeline_from_config(cfg, index, load_models=True)
    param_breakdown = check_parameter_budget(pipeline.get_models_dict(), enforce=True)
    top_k = int(cfg.get("retrieval", {}).get("top_k", 50))

    with SystemProfiler(models=pipeline.get_models_dict()) as prof:
        predictions, avg_ms = pipeline.retrieve_batch(queries, catalog=catalog, top_k=top_k)

    report = prof.build_report(num_queries=len(queries), enforce_budget=True)
    report.save(out_dir / "profile_codabench.json")

    query_order = [q.query_id for q in queries]
    csv_path, zip_path = export_codabench_submission(
        predictions=predictions,
        query_order=query_order,
        csv_path=out_dir / "submission.csv",
        zip_path=out_dir / args.zip_name,
        allowed_gallery_ids=catalog.image_ids,
        top_k=top_k,
    )
    print(
        f"SUCCESS: {len(query_order)} queries -> {csv_path} & {zip_path} | "
        f"avg={avg_ms:.2f} ms/q | peak_vram={report.peak_vram_mb:.1f} MB | "
        f"total_params={param_breakdown['total']:,}"
    )


if __name__ == "__main__":
    main()
