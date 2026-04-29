"""TIGER-style RQ-VAE: encoder → N residual quantizers → decoder."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import NamedTuple, cast

import torch
import torch.nn as nn

from .encoder import MLP
from .quantize import Quantize, QuantizeForwardMode


class TigerRQVAEOutput(NamedTuple):
    z_encoded: torch.Tensor
    z_q_latent: torch.Tensor
    x_hat: torch.Tensor
    codes: torch.Tensor
    quantized_per_level: list[torch.Tensor]
    residuals_per_level: list[torch.Tensor]
    quantize_loss_per_level: list[torch.Tensor]


class TigerRQVAE(nn.Module):
    """encoder(MLP) → D × Quantize → decoder(MLP)."""

    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        hidden_dims: Sequence[int],
        codebook_size: int | Sequence[int],
        n_layers: int = 3,
        commitment_weight: float = 0.25,
        do_kmeans_init: bool = True,
        kmeans_n_iters: int = 25,
        codebook_normalize: bool = False,
        sim_vq: bool = False,
        forward_mode: QuantizeForwardMode = QuantizeForwardMode.STE,
        encoder_dropout: float = 0.0,
        encoder_normalize_out: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        self.hidden_dims = list(hidden_dims)
        self.D = int(n_layers)
        self.commitment_weight = float(commitment_weight)
        self.forward_mode = forward_mode

        if isinstance(codebook_size, int):
            ks = [int(codebook_size)] * self.D
        else:
            ks = [int(k) for k in codebook_size]
            assert len(ks) == self.D, f"codebook_size sequence len {len(ks)} != D={self.D}"
        self.Ks: list[int] = ks
        self.K = ks[0]

        self.encoder = MLP(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            out_dim=self.embed_dim,
            dropout=encoder_dropout,
            normalize=encoder_normalize_out,
        )
        self.decoder = MLP(
            input_dim=self.embed_dim,
            hidden_dims=self.hidden_dims[::-1],
            out_dim=self.input_dim,
            dropout=encoder_dropout,
            normalize=False,
        )

        self.layers = nn.ModuleList(
            [
                Quantize(
                    embed_dim=self.embed_dim,
                    n_embed=k,
                    forward_mode=self.forward_mode,
                    do_kmeans_init=do_kmeans_init,
                    kmeans_n_iters=kmeans_n_iters,
                    codebook_normalize=codebook_normalize and (i == 0),
                    sim_vq=sim_vq,
                    commitment_weight=self.commitment_weight,
                )
                for i, k in enumerate(self.Ks)
            ]
        )


    def _layers(self) -> Iterator[Quantize]:
        for q in self.layers:
            yield cast(Quantize, q)

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device


    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_q)

    def forward(self, x: torch.Tensor, gumbel_t: float = 1.0) -> TigerRQVAEOutput:
        z = self.encode(x)
        residual = z
        codes_list: list[torch.Tensor] = []
        q_list: list[torch.Tensor] = []
        loss_list: list[torch.Tensor] = []
        residuals_list: list[torch.Tensor] = [residual]

        for layer in self._layers():
            out = layer(residual, temperature=gumbel_t)
            codes_list.append(out.ids)
            q_list.append(out.embeddings)
            loss_list.append(out.loss)
            residual = residual - out.embeddings
            residuals_list.append(residual)

        z_q_latent = sum(q_list)
        x_hat = self.decode(z_q_latent)

        return TigerRQVAEOutput(
            z_encoded=z,
            z_q_latent=z_q_latent,
            x_hat=x_hat,
            codes=torch.stack(codes_list, dim=-1),
            quantized_per_level=q_list,
            residuals_per_level=residuals_list,
            quantize_loss_per_level=loss_list,
        )


    @torch.no_grad()
    def get_codes(self, x: torch.Tensor) -> torch.Tensor:
        """No gradient: return ``(B, D)`` integer codes."""
        was_training = self.training
        self.eval()
        try:
            return self.forward(x).codes
        finally:
            self.train(was_training)

    @torch.no_grad()
    def reconstruct_from_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """``(B, D)`` codes -> reconstructed input via the decoder."""
        assert codes.shape[-1] == self.D, (
            f"reconstruct_from_codes: codes last dim {codes.shape[-1]} != D={self.D}"
        )
        z_q_latent = torch.zeros(
            codes.shape[0], self.embed_dim, device=codes.device, dtype=self.encoder.mlp[0].weight.dtype
        )
        for i, layer in enumerate(self._layers()):
            z_q_latent = z_q_latent + layer.get_item_embeddings(codes[:, i])
        return self.decode(z_q_latent)

    @torch.no_grad()
    def utilization(self, last_codes: torch.Tensor) -> list[float]:
        """Fraction of unique codes per level for the last batch."""
        assert last_codes.shape[-1] == self.D
        return [
            float(last_codes[:, i].unique().numel()) / self.Ks[i] for i in range(self.D)
        ]
