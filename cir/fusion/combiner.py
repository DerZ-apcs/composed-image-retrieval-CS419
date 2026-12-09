"""Trainable image-text Combiner for Composed Image Retrieval (CLIP4Cir-style)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Combiner(nn.Module):
    """Residual + gating Combiner network operating on frozen or fine-tuned embeddings.

    Given L2-normalised image embedding ``img_feat`` [B, D] and text embedding
    ``text_feat`` [B, D], learns a residual composed representation and
    per-sample scalar gates to blend it with the original modalities.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 2048,
        dropout: float = 0.5,
        logit_scale_init: float = 10.0,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)

        self.img_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
        )
        self.combiner_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim * 2, self.embed_dim),
        )
        self.dynamic_scalar = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, 2),
        )
        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init)).log())

    def forward(self, img_feat: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised composed embeddings of shape [B, D]."""
        img_p = self.img_proj(img_feat)
        txt_p = self.text_proj(text_feat)
        joint = torch.cat([img_p, txt_p], dim=-1)

        residual = self.combiner_mlp(joint)
        weights = torch.sigmoid(self.dynamic_scalar(joint))
        composed = (
            residual
            + weights[:, 0:1] * img_feat
            + weights[:, 1:2] * text_feat
        )
        return F.normalize(composed, dim=-1)

    def contrastive_loss(
        self,
        img_feat: torch.Tensor,
        text_feat: torch.Tensor,
        target_feat: torch.Tensor,
        hard_neg_feats: torch.Tensor | None = None,
        hard_neg_mask: torch.Tensor | None = None,
        hard_neg_margin: float = 0.05,
        symmetric_weight: float = 0.2,
    ) -> torch.Tensor:
        """In-batch InfoNCE loss with optional explicit img_set hard negatives & margin.

        Parameters
        ----------
        hard_neg_feats:
            Optional [B, M, D] explicit hard negative image embeddings (e.g. from
            CIRR ``img_set["members"]`` excluding reference & target).
        hard_neg_mask:
            Boolean tensor [B, M] indicating valid hard negative slots.
        hard_neg_margin:
            Additive cosine margin applied to each query's own hard negatives.
        symmetric_weight:
            Weight for reverse target-to-query contrastive loss within the batch.
        """
        composed = self.forward(img_feat, text_feat)
        target_n = F.normalize(target_feat, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)

        batch_logits = scale * (composed @ target_n.t())  # [B, B]
        labels = torch.arange(batch_logits.size(0), device=batch_logits.device)

        if hard_neg_feats is not None and hard_neg_feats.numel() > 0:
            hn_n = F.normalize(hard_neg_feats, dim=-1)  # [B, M, D]
            # Per-query hard-negative similarity: [B, M]
            hn_sim = torch.einsum("bd,bmd->bm", composed, hn_n)
            if hard_neg_margin != 0.0:
                hn_sim = hn_sim + float(hard_neg_margin)
            hn_logits = scale * hn_sim
            if hard_neg_mask is not None:
                hn_logits = hn_logits.masked_fill(~hard_neg_mask, -1e4)
            full_logits = torch.cat([batch_logits, hn_logits], dim=1)  # [B, B + M]
            loss_q2t = F.cross_entropy(full_logits, labels)
        else:
            loss_q2t = F.cross_entropy(batch_logits, labels)

        if symmetric_weight > 0.0:
            loss_t2q = F.cross_entropy(batch_logits.t(), labels)
            return (1.0 - symmetric_weight) * loss_q2t + symmetric_weight * loss_t2q
        return loss_q2t

    @torch.no_grad()
    def combine_numpy(
        self,
        img_vec: np.ndarray,
        text_vec: np.ndarray,
        device: str = "cpu",
    ) -> np.ndarray:
        """Inference helper for single [D] numpy vectors."""
        self.eval()
        img_t = torch.from_numpy(np.asarray(img_vec, dtype=np.float32)).reshape(1, -1).to(device)
        txt_t = torch.from_numpy(np.asarray(text_vec, dtype=np.float32)).reshape(1, -1).to(device)
        out = self.forward(img_t, txt_t)
        return out[0].cpu().numpy().astype(np.float32)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "embed_dim": self.embed_dim,
                "hidden_dim": self.hidden_dim,
                "dropout": self.dropout_p,
                "state_dict": self.state_dict(),
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "Combiner":
        ckpt = torch.load(Path(path), map_location=device, weights_only=True)
        model = cls(
            embed_dim=int(ckpt["embed_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            dropout=float(ckpt.get("dropout", 0.5)),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        model.eval()
        return model
