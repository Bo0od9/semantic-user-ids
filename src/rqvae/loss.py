"""Monitoring metrics for RQ-VAE."""

from __future__ import annotations

from typing import TypedDict

import torch


class RQVAEMetrics(TypedDict):
    """Structured monitoring metrics for one RQ-VAE forward pass."""

    recon: torch.Tensor
    commit: torch.Tensor
    codebook: torch.Tensor
    per_level: list[torch.Tensor]
    total: torch.Tensor


def compute_rqvae_metrics(
    z: torch.Tensor,
    z_q: torch.Tensor,
    quantized_per_level: list[torch.Tensor],
    residuals_per_level: list[torch.Tensor],
    commitment_cost: float = 0.25,
) -> RQVAEMetrics:
    """Compute monitoring metrics for one forward pass."""
    assert len(quantized_per_level) == len(residuals_per_level) - 1, (
        f"quantized_per_level (len {len(quantized_per_level)}) and "
        f"residuals_per_level (len {len(residuals_per_level)}) must differ by 1"
    )

    recon = ((z - z_q) ** 2).mean()

    commit = torch.zeros((), device=z.device, dtype=z.dtype)
    codebook = torch.zeros((), device=z.device, dtype=z.dtype)
    per_level: list[torch.Tensor] = []
    for d, q in enumerate(quantized_per_level):
        r = residuals_per_level[d]
        commit = commit + ((r - q.detach()) ** 2).mean()
        codebook = codebook + ((r.detach() - q) ** 2).mean()
        per_level.append((residuals_per_level[d + 1] ** 2).mean())

    total = recon + commitment_cost * commit

    return RQVAEMetrics(
        recon=recon,
        commit=commit,
        codebook=codebook,
        per_level=per_level,
        total=total,
    )


class RQVAEWithEncoderLossComponents(TypedDict):
    """Loss components for ``RQVAEWithEncoder`` training."""

    recon: torch.Tensor
    commit: torch.Tensor
    codebook_mirror: torch.Tensor
    per_level: list[torch.Tensor]
    total: torch.Tensor


def compute_rqvae_with_encoder_loss(
    z: torch.Tensor,
    z_hat: torch.Tensor,
    quantized_per_level: list[torch.Tensor],
    residuals_per_level: list[torch.Tensor],
    commitment_cost: float = 0.25,
) -> RQVAEWithEncoderLossComponents:
    """Loss for RQ-VAE with learnable encoder/decoder (van den Oord 2017)."""
    assert len(quantized_per_level) == len(residuals_per_level) - 1, (
        f"quantized_per_level (len {len(quantized_per_level)}) and "
        f"residuals_per_level (len {len(residuals_per_level)}) must differ by 1"
    )

    recon = ((z - z_hat) ** 2).mean()

    commit = torch.zeros((), device=z.device, dtype=z.dtype)
    codebook_mirror = torch.zeros((), device=z.device, dtype=z.dtype)
    per_level: list[torch.Tensor] = []
    for d, q in enumerate(quantized_per_level):
        r = residuals_per_level[d]
        commit = commit + ((r - q.detach()) ** 2).mean()
        codebook_mirror = codebook_mirror + ((r.detach() - q) ** 2).mean()
        per_level.append((residuals_per_level[d + 1] ** 2).mean())

    total = recon + commitment_cost * commit

    return RQVAEWithEncoderLossComponents(
        recon=recon,
        commit=commit,
        codebook_mirror=codebook_mirror,
        per_level=per_level,
        total=total,
    )
