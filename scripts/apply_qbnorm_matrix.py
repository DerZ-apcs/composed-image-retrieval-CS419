"""Apply offline Train-QueryBank QB-Norm to any precomputed [N_q, N_gal] similarity matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply QB-Norm hubness prior to a similarity matrix.")
    parser.add_argument("--sim-matrix", required=True, help="Input [N_q, N_gal] .npy")
    parser.add_argument("--train-sim-matrix", required=True, help="Train [N_train, N_gal] .npy against same gallery")
    parser.add_argument("--temperature", type=float, default=20.0)
    parser.add_argument("--beta", type=float, default=0.45)
    parser.add_argument("--output", required=True, help="Output adjusted [N_q, N_gal] .npy")
    args = parser.parse_args()

    sim = np.load(args.sim_matrix).astype(np.float32)
    tr_sim = np.load(args.train_sim_matrix, mmap_mode="r")
    tau = float(args.temperature)

    # Compute log-sum-exp column-wise over train queries in chunks
    n_gal = sim.shape[1]
    prior = np.empty(n_gal, dtype=np.float32)
    for start in range(0, n_gal, 512):
        end = min(start + 512, n_gal)
        chunk = np.asarray(tr_sim[:, start:end], dtype=np.float32)
        chunk = np.where(chunk >= -1e8, chunk, -10.0)
        logits = tau * chunk
        m = logits.max(axis=0, keepdims=True)
        lse = m.squeeze(0) + np.log(np.exp(logits - m).sum(axis=0) + 1e-12)
        prior[start:end] = lse / tau

    valid = sim >= -1e8
    adjusted = np.where(valid, sim - float(args.beta) * prior[None, :], sim).astype(np.float32)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, adjusted)
    print(f"Saved QB-Norm adjusted matrix {adjusted.shape} -> {out}")


if __name__ == "__main__":
    main()
