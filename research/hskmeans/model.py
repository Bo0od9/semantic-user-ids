"""Hierarchical spherical k-means tokenizer for USER semantic IDs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import torch
import torch.nn as nn


class HSKMeansOutput(TypedDict):
    """RQVAE-like output so analysis helpers can be reused where meaningful."""

    z_q: torch.Tensor
    codes: torch.Tensor
    quantized_per_level: list[torch.Tensor]
    residuals_per_level: list[torch.Tensor]


def _normalize_rows_torch(x: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(eps)
    return x / norm


class HSKMeansQuantizer(nn.Module):
    """Top-down spherical k-means tree with global node ids per level."""

    def __init__(
        self,
        d: int,
        branching: Sequence[int],
        nodes_per_level: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.branching = [int(k) for k in branching]
        assert self.branching and all(k >= 1 for k in self.branching), (
            f"branching must be a non-empty positive sequence, got {branching!r}"
        )
        self.D = len(self.branching)
        self.nodes_per_level = (
            [int(n) for n in nodes_per_level] if nodes_per_level is not None else []
        )
        self.register_buffer("_fitted", torch.tensor(False))

        if self.nodes_per_level:
            self._register_tree_buffers(self.nodes_per_level)


    def _register_tree_buffers(self, nodes_per_level: Sequence[int]) -> None:
        assert len(nodes_per_level) == self.D, (
            f"nodes_per_level length {len(nodes_per_level)} != D={self.D}"
        )
        for level, n_nodes in enumerate(nodes_per_level):
            n = int(n_nodes)
            assert n >= 1, f"level {level} has no nodes"
            parent_count = 1 if level == 0 else int(nodes_per_level[level - 1])
            self.register_buffer(
                f"assign_centroids_{level}", torch.zeros(n, self.d)
            )
            self.register_buffer(
                f"recon_centroids_{level}", torch.zeros(n, self.d)
            )
            self.register_buffer(
                f"child_offsets_{level}",
                torch.zeros(parent_count + 1, dtype=torch.long),
            )

    def set_tree(
        self,
        assign_centroids: Sequence[torch.Tensor],
        recon_centroids: Sequence[torch.Tensor],
        child_offsets: Sequence[torch.Tensor],
    ) -> None:
        """Install fitted tree buffers."""
        assert len(assign_centroids) == len(recon_centroids) == len(child_offsets) == self.D
        if self.nodes_per_level:
            raise RuntimeError("tree buffers are already registered")

        nodes = [int(c.shape[0]) for c in assign_centroids]
        self.nodes_per_level = nodes
        self._register_tree_buffers(nodes)

        with torch.no_grad():
            for level in range(self.D):
                ac = assign_centroids[level].to(torch.float32)
                rc = recon_centroids[level].to(torch.float32)
                off = child_offsets[level].to(torch.long)
                assert ac.shape == (nodes[level], self.d)
                assert rc.shape == (nodes[level], self.d)
                parent_count = 1 if level == 0 else nodes[level - 1]
                assert off.shape == (parent_count + 1,)
                getattr(self, f"assign_centroids_{level}").copy_(ac)
                getattr(self, f"recon_centroids_{level}").copy_(rc)
                getattr(self, f"child_offsets_{level}").copy_(off)
            self._fitted.fill_(True)

    def mark_fitted(self) -> None:
        self._fitted.fill_(True)

    def is_fitted(self) -> bool:
        return bool(self._fitted.item())


    def _assign_centroids(self, level: int) -> torch.Tensor:
        return getattr(self, f"assign_centroids_{level}")

    def _recon_centroids(self, level: int) -> torch.Tensor:
        return getattr(self, f"recon_centroids_{level}")

    def _child_offsets(self, level: int) -> torch.Tensor:
        return getattr(self, f"child_offsets_{level}")

    @property
    def code_vocab_size(self) -> int:
        """Smallest scalar K that can hold every global node id."""
        assert self.nodes_per_level, "model is not fitted"
        return int(max(self.nodes_per_level))


    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """Return global path codes ``(N, D)`` for input vectors ``z``."""
        assert self.is_fitted(), "HSKMeansQuantizer not fitted yet"
        assert z.shape[-1] == self.d, f"z dim {z.shape[-1]} != d={self.d}"

        z_norm = _normalize_rows_torch(z.to(torch.float32))
        n = int(z.shape[0])
        codes_per_level: list[torch.Tensor] = []
        parent = torch.zeros(n, dtype=torch.long, device=z.device)

        for level in range(self.D):
            centers = self._assign_centroids(level).to(z.device)
            offsets = self._child_offsets(level).to(z.device)
            code_l = torch.empty(n, dtype=torch.long, device=z.device)

            for parent_id in torch.unique(parent).tolist():
                p = int(parent_id)
                mask = parent == p
                start = int(offsets[p].item())
                end = int(offsets[p + 1].item())
                assert end > start, f"level {level} parent {p} has no children"
                sims = z_norm[mask] @ centers[start:end].T
                local = sims.argmax(dim=-1)
                code_l[mask] = start + local

            codes_per_level.append(code_l)
            parent = code_l

        return torch.stack(codes_per_level, dim=-1)

    @torch.no_grad()
    def reconstruct(self, codes: torch.Tensor, level: int | None = None) -> torch.Tensor:
        """Return input-space centroid for the prefix ending at ``level``."""
        assert self.is_fitted(), "HSKMeansQuantizer not fitted yet"
        assert codes.dim() == 2 and codes.shape[-1] == self.D, (
            f"codes must be (N, D={self.D}); got {tuple(codes.shape)}"
        )
        lvl = self.D - 1 if level is None else int(level)
        assert 0 <= lvl < self.D
        return self._recon_centroids(lvl).to(codes.device)[codes[:, lvl]]

    def forward(self, z: torch.Tensor) -> HSKMeansOutput:
        codes = self.encode(z)
        prefix_centroids = [
            self.reconstruct(codes, level=level).to(z.device) for level in range(self.D)
        ]
        z_q = prefix_centroids[-1]

        quantized_per_level: list[torch.Tensor] = []
        prev = torch.zeros_like(z_q)
        for c in prefix_centroids:
            quantized_per_level.append(c - prev)
            prev = c

        residuals_per_level = [z]
        residuals_per_level.extend(z - c for c in prefix_centroids)

        return HSKMeansOutput(
            z_q=z_q,
            codes=codes,
            quantized_per_level=quantized_per_level,
            residuals_per_level=residuals_per_level,
        )
