"""RK-Means quantizer in the style of GRID (Ju et al., 2025)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import torch
import torch.nn as nn


class RKMeansQuantizerOutput(TypedDict):
    """Mirrors ``RQVAEOutput`` so analysis.py is one-to-one compatible."""

    z_q: torch.Tensor
    codes: torch.Tensor
    quantized_per_level: list[torch.Tensor]
    residuals_per_level: list[torch.Tensor]


class RKMeansQuantizer(nn.Module):
    """D levels of residual k-means with optional per-level ZCA whitening."""

    def __init__(
        self,
        d: int,
        D: int,
        K: int | Sequence[int],
        decorrelate: bool = False,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.D = int(D)
        if isinstance(K, int):
            self.Ks: list[int] = [int(K)] * self.D
        else:
            self.Ks = [int(k) for k in K]
            assert len(self.Ks) == self.D, (
                f"K is a sequence of length {len(self.Ks)} but D={self.D}"
            )
        self.K = self.Ks[0]
        self.decorrelate = bool(decorrelate)

        self.codebooks = nn.ModuleList(
            [_CodebookBuffer(k=k, d=self.d) for k in self.Ks]
        )

        if self.decorrelate:
            self.register_buffer("means", torch.zeros(self.D, self.d))
            self.register_buffer("A", torch.zeros(self.D, self.d, self.d))
            self.register_buffer("A_inv", torch.zeros(self.D, self.d, self.d))
        self.register_buffer("_fitted", torch.tensor(False))


    def mark_fitted(self) -> None:
        self._fitted.fill_(True)

    def is_fitted(self) -> bool:
        return bool(self._fitted.item())

    def _level_codebook(self, level: int) -> torch.Tensor:
        """Codebook of level ``level`` in assignment space: ``(K_l, d)``."""
        return self.codebooks[level].codebook

    def _to_assignment_space(self, residual: torch.Tensor, level: int) -> torch.Tensor:
        """Map a residual into the space where the codebook of ``level`` lives."""
        if not self.decorrelate:
            return residual
        mu = self.means[level]
        A = self.A[level]
        return (residual - mu) @ A.T

    def _to_input_space(self, q_assignment: torch.Tensor, level: int) -> torch.Tensor:
        """Inverse mapping of a quantized vector from assignment space back to input space."""
        if not self.decorrelate:
            return q_assignment
        A_inv = self.A_inv[level]
        mu = self.means[level]
        return q_assignment @ A_inv.T + mu

    @torch.no_grad()
    def _assign_level(self, residual: torch.Tensor, level: int) -> torch.Tensor:
        """Nearest-neighbour assignment in the assignment space of ``level``."""
        cb = self._level_codebook(level)
        y = self._to_assignment_space(residual, level)
        dists = (
            y.pow(2).sum(dim=-1, keepdim=True)
            - 2 * y @ cb.T
            + cb.pow(2).sum(dim=-1).unsqueeze(0)
        )
        return dists.argmin(dim=-1)

    def forward(self, z: torch.Tensor) -> RKMeansQuantizerOutput:
        assert self.is_fitted(), "RKMeansQuantizer not fitted yet — call fit_rkmeans first"
        residual = z
        codes_list: list[torch.Tensor] = []
        quantized_list: list[torch.Tensor] = []
        residuals_list: list[torch.Tensor] = [residual]

        for level in range(self.D):
            codes_l = self._assign_level(residual, level)
            q_assignment = self._level_codebook(level)[codes_l]
            q_input = self._to_input_space(q_assignment, level)
            codes_list.append(codes_l)
            quantized_list.append(q_input)
            residual = residual - q_input
            residuals_list.append(residual)

        codes_stacked = torch.stack(codes_list, dim=-1)
        z_q = z - residual

        return RKMeansQuantizerOutput(
            z_q=z_q,
            codes=codes_stacked,
            quantized_per_level=quantized_list,
            residuals_per_level=residuals_list,
        )

    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward(z)["codes"]

    @torch.no_grad()
    def reconstruct(self, codes: torch.Tensor) -> torch.Tensor:
        """``z_q = Σ_l input-space-codebook_l[codes[:, l]]``."""
        assert codes.shape[-1] == self.D, (
            f"codes last dim {codes.shape[-1]} must equal D={self.D}"
        )
        cb0 = self._level_codebook(0)
        z_q = torch.zeros(codes.shape[0], self.d, device=cb0.device, dtype=cb0.dtype)
        for level in range(self.D):
            q_assignment = self._level_codebook(level)[codes[:, level]]
            z_q = z_q + self._to_input_space(q_assignment, level)
        return z_q

    def utilization(self) -> list[float]:
        """Stub: utilisation is computed on training data and stored in metrics.json."""
        return [1.0] * self.D

    def codebook_matrices(self) -> torch.Tensor:
        """Stacked codebooks in input space, shape ``(D, K, d)``."""
        assert all(k == self.Ks[0] for k in self.Ks), (
            "codebook_matrices доступна только для симметричного K"
        )
        mats = []
        for level in range(self.D):
            cb = self._level_codebook(level)
            if self.decorrelate:
                cb_input = cb @ self.A_inv[level].T + self.means[level]
            else:
                cb_input = cb
            mats.append(cb_input)
        return torch.stack(mats, dim=0)


class _CodebookBuffer(nn.Module):
    """Thin wrapper holding one codebook buffer."""

    codebook: torch.Tensor

    def __init__(self, k: int, d: int) -> None:
        super().__init__()
        self.K = int(k)
        self.d = int(d)
        self.register_buffer("codebook", torch.zeros(self.K, self.d))
