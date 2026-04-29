"""Quantizer for the TIGER-style RQ-VAE."""

from __future__ import annotations

from enum import Enum
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizeForwardMode(Enum):
    STE = "ste"
    GUMBEL_SOFTMAX = "gumbel_softmax"
    ROTATION_TRICK = "rotation_trick"


class QuantizeOutput(NamedTuple):
    embeddings: torch.Tensor
    ids: torch.Tensor
    loss: torch.Tensor




def _gumbel_softmax(
    logits: torch.Tensor, temperature: float, eps: float = 1e-12
) -> torch.Tensor:
    """Standard Gumbel-softmax sample."""
    u = torch.rand_like(logits).clamp_min(eps)
    g = -torch.log(-torch.log(u))
    y = (logits + g) / max(temperature, 1e-12)
    return F.softmax(y, dim=-1)


@torch.no_grad()
def _kmeans_init_(weight: torch.Tensor, x: torch.Tensor, n_iters: int = 25) -> None:
    """Lloyd initialisation for ``weight`` ``(K, d)`` from a batch ``x`` ``(B, d)``."""
    K, d = weight.shape
    B = x.shape[0]
    device = x.device
    if B == 0:
        raise ValueError("kmeans_init: пустой батч")
    if B < K:
        idx = torch.randint(0, B, (K,), device=device)
    else:
        idx = torch.randperm(B, device=device)[:K]
    centroids = x[idx].clone()

    for _ in range(int(n_iters)):
        d2 = (
            (x ** 2).sum(dim=-1, keepdim=True)
            - 2 * x @ centroids.T
            + (centroids ** 2).sum(dim=-1).unsqueeze(0)
        )
        assign = d2.argmin(dim=-1)
        one_hot = F.one_hot(assign, num_classes=K).to(x.dtype)
        n_k = one_hot.sum(dim=0)
        sum_x = one_hot.T @ x
        mask = n_k > 0
        new_centroids = centroids.clone()
        new_centroids[mask] = sum_x[mask] / n_k[mask].unsqueeze(1)
        centroids = new_centroids
    weight.data.copy_(centroids)


def _rotation_trick(
    u: torch.Tensor, q: torch.Tensor, e: torch.Tensor
) -> torch.Tensor:
    """Efficient rotation-trick transform (Fifty et al. 2024, sect. 4.2)."""
    e_ = e.unsqueeze(1)
    w = F.normalize(u + q, p=2, dim=1, eps=1e-6).detach()
    w_col = w.unsqueeze(-1)
    w_row = w.unsqueeze(1)
    u_col = u.unsqueeze(-1).detach()
    q_row = q.unsqueeze(1).detach()
    return (e_ - 2 * (e_ @ w_col @ w_row) + 2 * (e_ @ u_col @ q_row)).squeeze(1)




class Quantize(nn.Module):
    """One quantisation level with a trainable ``nn.Embedding`` codebook."""

    def __init__(
        self,
        embed_dim: int,
        n_embed: int,
        forward_mode: QuantizeForwardMode = QuantizeForwardMode.STE,
        do_kmeans_init: bool = True,
        kmeans_n_iters: int = 25,
        codebook_normalize: bool = False,
        sim_vq: bool = False,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.n_embed = int(n_embed)
        self.forward_mode = forward_mode
        self.do_kmeans_init = bool(do_kmeans_init)
        self.kmeans_n_iters = int(kmeans_n_iters)
        self.codebook_normalize = bool(codebook_normalize)
        self.sim_vq = bool(sim_vq)
        self.commitment_weight = float(commitment_weight)

        self.embedding = nn.Embedding(self.n_embed, self.embed_dim)
        self.out_proj: nn.Module
        if self.sim_vq:
            self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        else:
            self.out_proj = nn.Identity()

        self.register_buffer(
            "_kmeans_initted", torch.tensor(False), persistent=True
        )
        self._init_weights()


    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def _init_weights(self) -> None:
        nn.init.uniform_(self.embedding.weight, -1 / self.n_embed, 1 / self.n_embed)
        if isinstance(self.out_proj, nn.Linear):
            nn.init.eye_(self.out_proj.weight)

    def _codebook(self) -> torch.Tensor:
        cb = self.out_proj(self.embedding.weight)
        if self.codebook_normalize:
            cb = F.normalize(cb, p=2, dim=-1, eps=1e-12)
        return cb

    @torch.no_grad()
    def get_item_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """Fetch ``out_proj(embedding(ids))`` with optional normalisation."""
        emb = self.out_proj(self.embedding(ids))
        if self.codebook_normalize:
            emb = F.normalize(emb, p=2, dim=-1, eps=1e-12)
        return emb

    @torch.no_grad()
    def utilization(self, ids: torch.Tensor) -> float:
        """Fraction of unique codes among the last ``ids``."""
        return float(ids.unique().numel()) / self.n_embed


    def _distances(self, x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        """L2-squared between ``x`` ``(B, d)`` and ``codebook`` ``(K, d)`` -> ``(B, K)``."""
        return (
            (x ** 2).sum(dim=-1, keepdim=True)
            - 2 * x @ codebook.T
            + (codebook ** 2).sum(dim=-1).unsqueeze(0)
        )

    def forward(self, x: torch.Tensor, temperature: float = 1.0) -> QuantizeOutput:
        assert x.shape[-1] == self.embed_dim, (
            f"Quantize: input dim {x.shape[-1]} != embed_dim {self.embed_dim}"
        )

        if self.do_kmeans_init and not bool(self._kmeans_initted.item()):
            _kmeans_init_(self.embedding.weight, x.detach(), n_iters=self.kmeans_n_iters)
            if isinstance(self.out_proj, nn.Linear):
                with torch.no_grad():
                    nn.init.eye_(self.out_proj.weight)
            self._kmeans_initted.fill_(True)

        codebook = self._codebook()
        dist = self._distances(x, codebook)
        ids = dist.detach().argmin(dim=-1)

        if self.training:
            if self.forward_mode == QuantizeForwardMode.GUMBEL_SOFTMAX:
                weights = _gumbel_softmax(-dist, temperature=temperature)
                emb = weights @ codebook
                emb_out = emb
                target_for_loss = emb
            elif self.forward_mode == QuantizeForwardMode.STE:
                emb = codebook[ids]
                emb_out = x + (emb - x).detach()
                target_for_loss = emb
            elif self.forward_mode == QuantizeForwardMode.ROTATION_TRICK:
                emb = codebook[ids]
                u = F.normalize(x, p=2, dim=-1, eps=1e-8)
                q = F.normalize(emb, p=2, dim=-1, eps=1e-8)
                rotated = _rotation_trick(u, q, x)
                scale = (
                    emb.norm(dim=-1, keepdim=True)
                    / (x.norm(dim=-1, keepdim=True) + 1e-6)
                ).detach()
                emb_out = rotated * scale
                target_for_loss = emb
            else:
                raise ValueError(f"unknown forward_mode {self.forward_mode}")
        else:
            emb_out = codebook[ids]
            target_for_loss = emb_out

        emb_loss = ((x.detach() - target_for_loss) ** 2).sum(dim=-1)
        query_loss = ((x - target_for_loss.detach()) ** 2).sum(dim=-1)
        loss = emb_loss + self.commitment_weight * query_loss

        return QuantizeOutput(embeddings=emb_out, ids=ids, loss=loss)
