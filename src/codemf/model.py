"""CodeOnlyMF: matrix factorisation scoring ``score(u, i) = z_u · v_i``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn

from ..sasrec.model import TrainableItemEncoder


CodeMFKind = Literal["learnable", "prefix_tokens"]


class CodeOnlyMF(nn.Module):
    def __init__(
        self,
        n_items: int,
        d_model: int,
        D: int,
        K: int,
        init_range: float = 0.02,
        *,
        code_kind: CodeMFKind = "learnable",
        code_K_per_level: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.n_items = int(n_items)
        self.d_model = int(d_model)
        self.D = int(D)
        self.K = int(K)
        self.code_kind = code_kind

        self.item_encoder = TrainableItemEncoder(self.n_items, self.d_model, init_range)

        if code_kind == "learnable":
            tables_K = [int(K)] * self.D
        elif code_kind == "prefix_tokens":
            if code_K_per_level is None:
                raise ValueError(
                    "code_kind='prefix_tokens' requires code_K_per_level"
                )
            tables_K = [int(k) for k in code_K_per_level]
            if len(tables_K) != self.D:
                raise ValueError(
                    f"code_K_per_level length {len(tables_K)} != D={self.D}"
                )
            if any(k < 2 for k in tables_K):
                raise ValueError(
                    "code_K_per_level entries must be ≥ 2 (1 OOV + ≥ 1 observed)"
                )
        else:
            raise ValueError(f"Unknown code_kind={code_kind!r}")

        self.code_K_per_level = tuple(tables_K)
        self.tables = nn.ModuleList(
            [nn.Embedding(k, self.d_model) for k in tables_K]
        )
        for emb in self.tables:
            nn.init.trunc_normal_(
                emb.weight, std=init_range, a=-2 * init_range, b=2 * init_range
            )

    def user_vector(self, codes: torch.Tensor) -> torch.Tensor:
        assert codes.dim() == 2 and codes.shape[-1] == self.D, (
            f"codes must be (B, D={self.D}); got shape {tuple(codes.shape)}"
        )
        out = codes.new_zeros(codes.shape[0], self.d_model, dtype=torch.float32)
        for d in range(self.D):
            out = out + self.tables[d](codes[:, d])
        return out

    def item_matrix(self) -> torch.Tensor:
        return self.item_encoder.item_matrix()

    def forward(
        self,
        codes: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(hidden (B, L, d_model), mask (B, L))`` with broadcast ``z_u``."""
        assert lengths.dim() == 1
        z_u = self.user_vector(codes)
        batch_size = int(lengths.shape[0])
        max_len = int(lengths.max().item()) if batch_size > 0 else 1
        device = z_u.device

        arange_l = torch.arange(max_len, device=device)
        mask = arange_l[None, :] < lengths[:, None]

        hidden = z_u.unsqueeze(1).expand(batch_size, max_len, self.d_model).contiguous()
        hidden = hidden * mask.unsqueeze(-1).to(hidden.dtype)
        return hidden, mask
