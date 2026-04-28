"""``WhitenedRQVAE`` wrapper over the base ``RQVAE`` with linear whitening."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.rqvae.model import RQVAE, RQVAEOutput

from .preprocess import Whitening


class WhitenedRQVAE(nn.Module):
    """Wrapper: input-space ``z`` <-> whitened ``y`` <-> codes."""

    mean_buf: torch.Tensor
    A_buf: torch.Tensor
    A_inv_buf: torch.Tensor

    def __init__(self, inner: RQVAE, whitening: Whitening) -> None:
        super().__init__()
        assert inner.d == whitening.d, (
            f"RQVAE.d={inner.d} != Whitening.d={whitening.d}"
        )
        self.inner = inner
        self.mode = whitening.mode
        self.eps = whitening.eps
        self.register_buffer(
            "mean_buf", torch.from_numpy(whitening.mean).to(torch.float32)
        )
        self.register_buffer(
            "A_buf", torch.from_numpy(whitening.A).to(torch.float32)
        )
        self.register_buffer(
            "A_inv_buf", torch.from_numpy(whitening.A_inv).to(torch.float32)
        )


    def whiten(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mean_buf) @ self.A_buf.T

    def unwhiten(self, y: torch.Tensor) -> torch.Tensor:
        return y @ self.A_inv_buf.T + self.mean_buf

    def unwhiten_delta(self, y: torch.Tensor) -> torch.Tensor:
        """No ``mu`` shift — for per-level contributions and linear codebook export."""
        return y @ self.A_inv_buf.T


    @property
    def d(self) -> int:
        return self.inner.d

    @property
    def D(self) -> int:
        return self.inner.D

    @property
    def Ks(self) -> list[int]:
        return list(self.inner.Ks)

    @property
    def K(self) -> int:
        return self.inner.K

    def forward(self, z: torch.Tensor) -> RQVAEOutput:
        """Forward in whitened space; returns raw inner output (in whitened space)."""
        y = self.whiten(z)
        return self.inner(y)

    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """``(B, D)`` codes — space-independent; what matters are the centroids."""
        y = self.whiten(z)
        return self.inner.encode(y)

    @torch.no_grad()
    def reconstruct_input_space(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum of codebooks (in whitened space) followed by inverse whitening."""
        y_q = self.inner.reconstruct(codes)
        return self.unwhiten(y_q)

    @torch.no_grad()
    def init_kmeans(self, z: torch.Tensor, n_iters: int = 10) -> None:
        self.inner.init_kmeans(self.whiten(z), n_iters=n_iters)

    @torch.no_grad()
    def update_codebooks(
        self,
        z: torch.Tensor,
        reset_dead_codes: bool = True,
    ) -> int:
        return self.inner.update_codebooks(
            self.whiten(z), reset_dead_codes=reset_dead_codes
        )

    @property
    def last_n_reset_per_level(self) -> list[int]:
        return list(self.inner.last_n_reset_per_level)

    def utilization(self) -> list[float]:
        return self.inner.utilization()

    def codebook_matrices(self) -> torch.Tensor:
        """Whitened-space codebook matrices ``(D, K, d)``."""
        return self.inner.codebook_matrices()

    @torch.no_grad()
    def input_space_codebook_matrices(self, include_mean_on_level_0: bool = True) -> torch.Tensor:
        """Export codebooks in input space."""
        whit_cbs = self.inner.codebook_matrices()
        out = self.unwhiten_delta(whit_cbs)
        if include_mean_on_level_0:
            mean = self.mean_buf.to(out.dtype).unsqueeze(0).unsqueeze(0)
            zero_adj = torch.cat([mean, torch.zeros_like(mean).repeat(self.D - 1, 1, 1)], dim=0)
            out = out + zero_adj
        return out


    def save(self, save_dir: str | Path) -> None:
        """Save in a format compatible with the base ``RQVAE`` format."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "wrapper_kind": "whitened_rqvae",
                "whitening_mode": self.mode,
                "whitening_eps": self.eps,
                "D": self.D,
                "Ks": list(self.Ks),
                "d": self.d,
            },
            save_dir / "model_best.pth",
        )
        Whitening(
            mean=self.mean_buf.detach().cpu().numpy().astype(np.float64),
            A=self.A_buf.detach().cpu().numpy().astype(np.float64),
            A_inv=self.A_inv_buf.detach().cpu().numpy().astype(np.float64),
            mode=self.mode,
            eps=self.eps,
            d=self.d,
        ).save(save_dir / "transform.npz")


    @classmethod
    def from_trained(
        cls,
        inner: RQVAE,
        whitening: Whitening,
    ) -> "WhitenedRQVAE":
        return cls(inner=inner, whitening=whitening)
