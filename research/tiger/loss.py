"""Loss functions for the TIGER-style RQ-VAE."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch


class TigerLossComponents(NamedTuple):
    total: torch.Tensor
    reconstruction: torch.Tensor
    quantize_total: torch.Tensor
    quantize_per_level: list[torch.Tensor]


def reconstruction_mse(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Per-element MSE over ``dim=-1``; output shape ``(B,)``."""
    return ((x_hat - x) ** 2).mean(dim=-1)


def aggregate_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    quantize_loss_per_level: Sequence[torch.Tensor],
) -> TigerLossComponents:
    """Collapse components into a scalar ``total`` (mean over the batch)."""
    rec = reconstruction_mse(x_hat, x)
    qz_total = sum(quantize_loss_per_level)
    total = (rec + qz_total).mean()
    return TigerLossComponents(
        total=total,
        reconstruction=rec.mean(),
        quantize_total=qz_total.mean(),
        quantize_per_level=[q.mean() for q in quantize_loss_per_level],
    )
