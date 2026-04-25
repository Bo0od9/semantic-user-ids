"""Residual-quantised VAE for hierarchical semantic user IDs."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TypedDict, cast

import torch
import torch.nn as nn

from .codebook import VectorQuantizer


class RQVAEOutput(TypedDict):
    """Structured result of ``RQVAE.forward``."""

    z_q: torch.Tensor
    codes: torch.Tensor
    quantized_per_level: list[torch.Tensor]
    residuals_per_level: list[torch.Tensor]


class RQVAE(nn.Module):
    """D-level residual vector-quantizer."""

    def __init__(
        self,
        d: int,
        D: int,
        K: int | list[int] | tuple[int, ...],
        ema_decay: float = 0.99,
        dead_code_threshold: float = 1.0,
        init_range: float = 0.02,
        laplace_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.D = int(D)
        if isinstance(K, int):
            ks = [int(K)] * self.D
        else:
            ks = [int(k) for k in K]
            assert len(ks) == self.D, (
                f"K is a sequence of length {len(ks)} but D={self.D}; "
                "must provide one K per level"
            )
        self.Ks: list[int] = ks
        self.K = self.Ks[0]
        self.codebooks = nn.ModuleList(
            [
                VectorQuantizer(
                    K=k,
                    d=d,
                    ema_decay=ema_decay,
                    dead_code_threshold=dead_code_threshold,
                    init_range=init_range,
                    laplace_eps=laplace_eps,
                )
                for k in self.Ks
            ]
        )
        self.last_n_reset_per_level: list[int] = [0] * self.D

    def _vqs(self) -> Iterator[VectorQuantizer]:
        """Typed iteration — ``nn.ModuleList`` erases element type to ``Module``."""
        for vq in self.codebooks:
            yield cast(VectorQuantizer, vq)

    def forward(self, z: torch.Tensor) -> RQVAEOutput:
        residual = z
        codes_list: list[torch.Tensor] = []
        quantized_list: list[torch.Tensor] = []
        residuals_list: list[torch.Tensor] = [residual]

        for vq in self._vqs():
            quantized, codes = vq(residual)
            codes_list.append(codes)
            quantized_list.append(quantized)
            residual = residual - quantized
            residuals_list.append(residual)

        codes_stacked = torch.stack(codes_list, dim=-1)
        z_q = z - residual

        return RQVAEOutput(
            z_q=z_q,
            codes=codes_stacked,
            quantized_per_level=quantized_list,
            residuals_per_level=residuals_list,
        )

    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """Return ``(B, D)`` code indices; same as ``forward(z)["codes"]``."""
        return self.forward(z)["codes"]

    @torch.no_grad()
    def reconstruct(self, codes: torch.Tensor) -> torch.Tensor:
        """``z_q = Σ_d codebook_d[codes[:, d]]`` — reverse of ``encode``."""
        assert codes.shape[-1] == self.D, (
            f"codes last dim {codes.shape[-1]} must equal D={self.D}"
        )
        cb0 = cast(VectorQuantizer, self.codebooks[0]).codebook
        z_q = torch.zeros(codes.shape[0], self.d, device=cb0.device, dtype=cb0.dtype)
        for i, vq in enumerate(self._vqs()):
            z_q = z_q + vq.codebook[codes[:, i]]
        return z_q

    @torch.no_grad()
    def init_kmeans(self, z: torch.Tensor, n_iters: int = 10) -> None:
        """Hierarchical k-means init: level 0 on ``z``, level d on residuals."""
        residual = z
        for vq in self._vqs():
            vq.init_kmeans(residual, n_iters=n_iters)
            quantized, _ = vq(residual)
            residual = residual - quantized

    @torch.no_grad()
    def update_codebooks(
        self,
        z: torch.Tensor,
        reset_dead_codes: bool = True,
    ) -> int:
        """EMA update + optional dead-code reset across all levels."""
        residual = z
        per_level: list[int] = [0] * self.D
        for level, vq in enumerate(self._vqs()):
            codes = vq._assign(residual)
            quantized = vq.codebook[codes].clone()
            vq.update_ema(residual, codes)
            if reset_dead_codes:
                per_level[level] = vq.reset_dead_codes(residual)
            residual = residual - quantized
        self.last_n_reset_per_level = per_level
        return int(sum(per_level))

    def utilization(self) -> list[float]:
        """Per-level codebook utilization; plan §2.1 requires > 50 % on each level."""
        return [vq.utilization() for vq in self._vqs()]

    def codebook_matrices(self) -> torch.Tensor:
        """Stacked codebooks, shape ``(D, K, d)`` — for later use in fusion §3.2."""
        return torch.stack([vq.codebook for vq in self._vqs()], dim=0)
