"""JointSASRecRQVAE: frozen SASRec-ID + RQ-VAE-with-encoder + residual-add head."""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn as nn

from ..sasrec.model import SASRec
from .model_with_encoder import RQVAEWithEncoder


class JointTrainOutput(TypedDict):
    fused: torch.Tensor
    mask: torch.Tensor
    z_hat: torch.Tensor
    z_q_latent: torch.Tensor
    z_q_latent_st: torch.Tensor
    e: torch.Tensor
    codes: torch.Tensor
    quantized_per_level: list[torch.Tensor]
    residuals_per_level: list[torch.Tensor]


class JointSASRecRQVAE(nn.Module):
    """Frozen SASRec-ID backbone + RQ-VAE-with-encoder + trainable fusion head."""

    def __init__(
        self,
        sasrec: SASRec,
        rqvae: RQVAEWithEncoder,
        freeze_sasrec: bool = True,
        warm_start: bool = True,
    ) -> None:
        super().__init__()
        self.sasrec = sasrec
        self.rqvae = rqvae
        self.d_model = sasrec.d_model
        self.d_latent = rqvae.d_latent
        self.freeze_sasrec = bool(freeze_sasrec)
        self.code_proj = nn.Linear(self.d_latent, self.d_model)

        if warm_start:
            with torch.no_grad():
                self.code_proj.weight.zero_()
                self.code_proj.bias.zero_()

        if self.freeze_sasrec:
            for p in self.sasrec.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True) -> "JointSASRecRQVAE":
        super().train(mode)
        if self.freeze_sasrec:
            self.sasrec.eval()
        return self

    def item_matrix(self) -> torch.Tensor:
        return self.sasrec.item_matrix()

    @property
    def item_encoder(self) -> nn.Module:
        return self.sasrec.item_encoder

    def forward(
        self,
        items_flat: torch.Tensor,
        lengths: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(fused, mask)`` — signature-compatible with FusionModel."""
        h, mask = self.sasrec(items_flat, lengths)
        rq_out = self.rqvae(z)
        contrib = self.code_proj(rq_out["z_q_latent_st"]).unsqueeze(1)
        fused = h + contrib
        return fused, mask

    def forward_train(
        self,
        items_flat: torch.Tensor,
        lengths: torch.Tensor,
        z: torch.Tensor,
    ) -> JointTrainOutput:
        """Full forward for joint loss — returns fused + recon + per-level pieces."""
        h, mask = self.sasrec(items_flat, lengths)
        rq_out = self.rqvae(z)
        contrib = self.code_proj(rq_out["z_q_latent_st"]).unsqueeze(1)
        fused = h + contrib
        return JointTrainOutput(
            fused=fused,
            mask=mask,
            z_hat=rq_out["z_hat"],
            z_q_latent=rq_out["z_q_latent"],
            z_q_latent_st=rq_out["z_q_latent_st"],
            e=rq_out["e"],
            codes=rq_out["codes"],
            quantized_per_level=rq_out["quantized_per_level"],
            residuals_per_level=rq_out["residuals_per_level"],
        )
