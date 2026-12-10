"""P4 step 2: train the hard-negative Combiner on cached SigLIP2 features from several datasets.

* Mixes any cached triplet splits (cirr_train, magicbrush, ip2p, later lasco).
* CIRR img_set members are used as explicit hard negatives; other datasets use in-batch negatives.
* Validates on CIRR val every epoch (R@K, Rsub@K, Avg = (R@5 + Rsub@1)/2) and keeps best.pt.
* Saves a full training state (last.pt) every ``--save-every-steps`` and each epoch;
  re-running the same command resumes from it (Colab disconnects).
* ``--init-from best.pt`` starts a new stage from trained weights, e.g. stage 2 with LaSCo:
      --datasets cirr_train magicbrush ip2p lasco --init-from <stage1>/best.pt --lr 3e-5 --epochs 10
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from cir.features import SplitFeatures, load_split_features
from cir.fusion import Combiner
from cir.fusion.score_fusion import cirr_metrics, mask_columns
from cir.pipeline import load_config

MAX_HARD_NEGS = 6


def build_training_set(feats: list[SplitFeatures], caps: dict[str, int], seed: int):
    """Return (bank [N_img, D], ref [N, D], txt [N, D], tgt_row [N], hn_rows [N, M], per-dataset counts)."""
    rng = np.random.default_rng(seed)
    banks, refs, txts, tgts, hns, counts = [], [], [], [], [], {}
    offset = 0
    for f in feats:
        ref, ok = f.pooled_refs()
        tgt = f.target_rows()
        valid = ok & (tgt >= 0)
        valid &= np.abs(f.img_embs[np.maximum(tgt, 0)]).sum(axis=1) > 0   # target image was readable
        idx = np.where(valid)[0]
        cap = caps.get(f.split)
        if cap and cap < len(idx):
            idx = np.sort(rng.choice(idx, size=cap, replace=False))
        hn = np.full((len(idx), MAX_HARD_NEGS), -1, dtype=np.int64)
        for k, qi in enumerate(idx):
            q = f.queries[qi]
            excl = set(q["refs"]) | set(q["targets"])
            rows = [r for r in f.rows([m for m in q["group"] if m not in excl]) if r >= 0][:MAX_HARD_NEGS]
            hn[k, : len(rows)] = np.asarray(rows) + offset
        banks.append(f.img_embs)
        refs.append(ref[idx])
        txts.append(f.txt_embs[idx])
        tgts.append(tgt[idx] + offset)
        hns.append(hn)
        counts[f.split] = int(len(idx))
        offset += f.img_embs.shape[0]
    return (np.concatenate(banks), np.concatenate(refs), np.concatenate(txts),
            np.concatenate(tgts), np.concatenate(hns), counts)


@torch.no_grad()
def evaluate_val(model: Combiner, val: SplitFeatures, device: str) -> dict[str, float]:
    model.eval()
    ref, _ = val.pooled_refs()
    q = model(torch.from_numpy(ref).to(device), torch.from_numpy(val.txt_embs).to(device))
    g = torch.from_numpy(val.img_embs).to(device)
    sims = (q @ g.T).float().cpu().numpy()
    ref_cols = [val.rows(qq["refs"]) for qq in val.queries]
    sims = mask_columns(sims, ref_cols)
    subset = [[c for c in val.rows([m for m in qq["group"] if m not in qq["refs"]]) if c >= 0] for qq in val.queries]
    return cirr_metrics(sims, val.target_rows(), subset)


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser(description="Train P4 Combiner on cached features (resumable).")
    p.add_argument("--config", default="configs/p4_siglip2_so400m.yaml")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--ckpt-dir", required=True, help="Writes last.pt, best.pt, train_log.jsonl, best_metrics.json")
    p.add_argument("--datasets", nargs="+", default=None, help="Default: train.datasets in config")
    p.add_argument("--val-split", default="cirr_val")
    p.add_argument("--cap", nargs="*", default=[], help="Per-dataset caps, e.g. ip2p=20000")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--save-every-steps", type=int, default=None)
    p.add_argument("--init-from", default=None, help="Combiner checkpoint to start a new stage from")
    p.add_argument("--no-resume", action="store_true", help="Ignore an existing last.pt")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = load_config(args.config)
    tcfg, ccfg = cfg.get("train", {}), cfg.get("combiner", {})
    datasets = args.datasets or tcfg.get("datasets", ["cirr_train"])
    epochs = args.epochs or int(tcfg.get("epochs", 30))
    batch_size = args.batch_size or int(tcfg.get("batch_size", 512))
    lr = args.lr or float(tcfg.get("lr", 1e-4))
    save_every = args.save_every_steps or int(tcfg.get("save_every_steps", 1000))
    caps = {k: int(v) for k, v in (c.split("=") for c in args.cap)}

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    feats = [load_split_features(args.cache_dir, s) for s in datasets]
    bank, ref, txt, tgt, hn, counts = build_training_set(feats, caps, args.seed)
    val = load_split_features(args.cache_dir, args.val_split)
    dim = bank.shape[1]
    print(f"Training triplets per dataset: {counts} (total {len(ref)}), image bank {bank.shape}")

    bank_t = torch.from_numpy(bank).to(device)
    ref_t, txt_t = torch.from_numpy(ref).to(device), torch.from_numpy(txt).to(device)
    tgt_t, hn_t = torch.from_numpy(tgt).to(device), torch.from_numpy(hn).to(device)

    model = Combiner(embed_dim=dim, hidden_dim=int(ccfg.get("hidden_dim", 2048)),
                     dropout=float(ccfg.get("dropout", 0.5))).to(device)
    if args.init_from:
        init = Combiner.load(args.init_from, device=device)
        model.load_state_dict(init.state_dict())
        print(f"Initialised weights from {args.init_from}")
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(tcfg.get("weight_decay", 1e-2)))
    steps_per_epoch = max(1, len(ref) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs * steps_per_epoch)

    ckpt_dir = Path(args.ckpt_dir)
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    run_sig = {"datasets": datasets, "counts": counts, "batch_size": batch_size, "epochs": epochs,
               "lr": lr, "init_from": args.init_from, "dim": dim}
    start_epoch, start_step, global_step, best = 1, 0, 0, -1.0
    if last_path.exists() and not args.no_resume:
        st = torch.load(last_path, map_location=device, weights_only=False)
        if st.get("run_sig") != run_sig:
            raise RuntimeError(
                f"{last_path} belongs to a different run ({st.get('run_sig')}).\n"
                "Use another --ckpt-dir for a new stage, or --no-resume to overwrite."
            )
        model.load_state_dict(st["model"])
        optim.load_state_dict(st["optim"])
        sched.load_state_dict(st["sched"])
        start_epoch, start_step = st["epoch"], st["step_in_epoch"]
        global_step, best = st["global_step"], st["best"]
        print(f"Resumed from {last_path}: epoch {start_epoch}, step {start_step}, best Avg {best:.4f}")

    def save_state(epoch: int, step_in_epoch: int) -> None:
        _atomic_save({"model": model.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(),
                      "epoch": epoch, "step_in_epoch": step_in_epoch, "global_step": global_step,
                      "best": best, "run_sig": run_sig}, last_path)

    log_path = ckpt_dir / "train_log.jsonl"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "run_config.json").write_text(json.dumps(run_sig, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        perm = torch.from_numpy(np.random.default_rng(args.seed + epoch).permutation(len(ref))).to(device)
        first = start_step if epoch == start_epoch else 0
        t0, total, n = perf_counter(), 0.0, 0
        for step in range(first, steps_per_epoch):
            b = perm[step * batch_size:(step + 1) * batch_size]
            b_hn = hn_t[b]
            mask = b_hn >= 0
            hn_feats = bank_t[b_hn.clamp_min(0)]
            loss = model.contrastive_loss(
                ref_t[b], txt_t[b], bank_t[tgt_t[b]],
                hard_neg_feats=hn_feats, hard_neg_mask=mask,
                hard_neg_margin=float(tcfg.get("hard_neg_margin", 0.05)),
                symmetric_weight=float(tcfg.get("symmetric_weight", 0.2)),
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            sched.step()
            global_step += 1
            total += float(loss.item())
            n += 1
            if global_step % save_every == 0:
                save_state(epoch, step + 1)
        metrics = evaluate_val(model, val, device)
        avg_loss = total / max(1, n)
        is_best = metrics.get("Avg", metrics["R@1"]) > best
        if is_best:
            best = metrics.get("Avg", metrics["R@1"])
            tmp = best_path.with_suffix(".tmp")
            model.save(tmp)
            os.replace(tmp, best_path)
            (ckpt_dir / "best_metrics.json").write_text(
                json.dumps({"epoch": epoch, **metrics, "run": run_sig}, indent=2), encoding="utf-8")
        save_state(epoch + 1, 0)
        rec = {"epoch": epoch, "loss": avg_loss, "time_s": round(perf_counter() - t0, 1), **metrics, "best": is_best}
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"Epoch {epoch:02d}/{epochs} loss={avg_loss:.4f} R@1={metrics['R@1']:.4f} R@5={metrics['R@5']:.4f} "
              f"R@50={metrics['R@50']:.4f} Rsub@1={metrics.get('Rsub@1', float('nan')):.4f} "
              f"Avg={metrics.get('Avg', float('nan')):.4f}{'  *best*' if is_best else ''}", flush=True)

    print(f"Done. Best Avg={best:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
