#!/usr/bin/env bash
set -euo pipefail

# Reproduce Phase 1 Ensemble (Codabench 0.679) on a 4GB+ GPU
# Prerequisites:
#   - uv sync --extra dev
#   - data/cirr/ (annotations + NLVR2 images)
#   - public-inputs/ & train-data/ (from Codabench)

PY=".venv/bin/python"

echo "[1/4] Training SigLIP2 Hard-Negative Combiner (seed=42)..."
$PY scripts/train_combiner.py \
  --config configs/baseline.yaml \
  --epochs 35 \
  --hard-neg-margin 0.05 \
  --seed 42 \
  --output artifacts/combiner/best_hn.pt \
  --query-bank-out artifacts/combiner/siglip2_qb.npy

echo "[2/4] Fine-tuning BAAI/BGE-VL-large Text+Projections (seed=42)..."
$PY scripts/finetune_bge_vl_text_proj.py \
  --epochs 10 \
  --batch-size 64 \
  --lr-text 1.5e-5 \
  --lr-proj 5e-5 \
  --hard-neg-margin 0.05 \
  --seed 42

echo "[3/4] Building BGE-VL val index + QB-Norm prior..."
$PY scripts/build_index.py \
  --config configs/bge_vl.yaml \
  --dataset cirr \
  --split val \
  --batch-size 64 \
  --output artifacts/bge_vl_val_index

$PY scripts/build_hubness.py \
  --config configs/bge_vl.yaml \
  --target-index-dir artifacts/bge_vl_val_index \
  --train-index-dir artifacts/bge_vl_cache/train/index \
  --method qbnorm \
  --temperature 20.0

echo "[4/4] Generating Codabench submission_phase1_ensemble.zip..."
$PY scripts/predict_codabench.py \
  --config configs/ensemble.yaml \
  --phase-dir public-inputs \
  --train-phase-dir train-data \
  --output-dir artifacts/codabench \
  --zip-name submission_phase1_ensemble.zip

echo "Done! Upload artifacts/codabench/submission_phase1_ensemble.zip to Codabench."
