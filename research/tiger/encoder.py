"""MLP encoder/decoder for the TIGER-style RQ-VAE."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Stack of ``Linear -> ReLU`` with a final Linear without activation."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        dropout: float = 0.0,
        normalize: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.out_dim = int(out_dim)
        self.hidden_dims = list(hidden_dims)
        self.dropout = float(dropout)
        self.normalize = bool(normalize)

        dims = [self.input_dim] + self.hidden_dims + [self.out_dim]

        layers: list[nn.Module] = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            layers.append(nn.Linear(in_d, out_d, bias=False))
            if i != len(dims) - 2:
                layers.append(nn.ReLU())
                if self.dropout != 0:
                    layers.append(nn.Dropout(self.dropout))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.input_dim, (
            f"MLP: ожидалось input_dim={self.input_dim}, получено {x.shape[-1]}"
        )
        out = self.mlp(x)
        if self.normalize:
            out = F.normalize(out, p=2, dim=-1, eps=1e-12)
        return out
