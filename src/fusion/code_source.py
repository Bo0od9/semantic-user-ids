"""Code-representation sources for the fusion head."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class LearnableHierarchicalCodes(nn.Module):
    """``D`` learnable embedding tables; output is ``Σ_d E_d[c_d]`` (plan §3.1)."""

    def __init__(self, D: int, K: int, d_code: int, init_range: float = 0.02) -> None:
        super().__init__()
        self.D = int(D)
        self.K = int(K)
        self.d_code = int(d_code)
        self.tables = nn.ModuleList(
            [nn.Embedding(K, d_code) for _ in range(D)]
        )
        for emb in self.tables:
            nn.init.trunc_normal_(
                emb.weight, std=init_range, a=-2 * init_range, b=2 * init_range
            )

    def forward(
        self,
        codes: torch.Tensor,
        level_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert codes.dim() == 2 and codes.shape[-1] == self.D, (
            f"codes must be (B, D={self.D}); got shape {tuple(codes.shape)}"
        )
        if level_mask is not None:
            assert level_mask.shape == (self.D,), (
                f"level_mask must be (D={self.D},); got {tuple(level_mask.shape)}"
            )

        out = codes.new_zeros(codes.shape[0], self.d_code, dtype=torch.float32)
        for d in range(self.D):
            if level_mask is not None and not bool(level_mask[d].item()):
                continue
            out = out + self.tables[d](codes[:, d])
        return out


class PrecomputedVectors(nn.Module):
    """Frozen per-user vector table indexed by dense user_idx (plan §3.2 / §3.5)."""

    vectors: torch.Tensor

    def __init__(self, vectors: torch.Tensor) -> None:
        super().__init__()
        assert vectors.dim() == 2, (
            f"vectors must be 2-D (n_users, d); got shape {tuple(vectors.shape)}"
        )
        self.register_buffer("vectors", vectors.to(torch.float32))

    @property
    def d_code(self) -> int:
        return int(self.vectors.shape[-1])

    def forward(self, user_idx: torch.Tensor) -> torch.Tensor:
        assert user_idx.dim() == 1 or user_idx.dim() == 2, (
            f"user_idx must be 1-D or (B, d_pre) float; got {tuple(user_idx.shape)}"
        )
        if user_idx.dtype in (torch.long, torch.int32, torch.int64):
            if user_idx.dim() == 1:
                return self.vectors[user_idx]
        if user_idx.dtype in (torch.float32, torch.float64):
            if user_idx.dim() == 2:
                return user_idx.to(self.vectors.dtype)
        raise ValueError(
            f"PrecomputedVectors: unsupported input dtype {user_idx.dtype} / "
            f"shape {tuple(user_idx.shape)} — expected 1-D long indices "
            f"or 2-D float batch"
        )


def build_permuted_user_codes(
    codes: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Row-level shuffle of a ``(n_users, D)`` code matrix (plan §3.1 control)."""
    assert codes.ndim == 2, f"codes must be 2-D; got shape {codes.shape}"
    rng = np.random.default_rng(seed)
    perm = rng.permutation(codes.shape[0])
    return codes[perm].copy()
