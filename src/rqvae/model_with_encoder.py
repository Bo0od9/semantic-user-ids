"""RQ-VAE with a learnable encoder/decoder pair around the quantizer."""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn as nn

from .model import RQVAE


_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class MLP(nn.Module):
    """Simple feed-forward MLP ``in_dim → hidden₁ → … → hiddenₙ → out_dim``."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: list[int],
        activation: str = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown activation {activation!r}; options: {sorted(_ACTIVATIONS)}"
            )
        act_cls = _ACTIVATIONS[activation]

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(act_cls())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RQVAEWithEncoderOutput(TypedDict):
    """Structured result of ``RQVAEWithEncoder.forward``."""

    z_hat: torch.Tensor
    codes: torch.Tensor
    z_q_latent: torch.Tensor
    z_q_latent_st: torch.Tensor
    e: torch.Tensor
    quantized_per_level: list[torch.Tensor]
    residuals_per_level: list[torch.Tensor]


class RQVAEWithEncoder(nn.Module):
    """RQ-VAE with learnable MLP encoder/decoder around the residual quantizer."""

    def __init__(
        self,
        d_in: int,
        d_latent: int,
        D: int,
        K: int,
        encoder_hidden_dims: list[int],
        decoder_hidden_dims: list[int],
        activation: str = "gelu",
        dropout: float = 0.0,
        ema_decay: float = 0.99,
        dead_code_threshold: float = 1.0,
        init_range: float = 0.02,
        laplace_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_latent = int(d_latent)
        self.D = int(D)
        self.K = int(K)

        self.encoder = MLP(
            in_dim=d_in,
            out_dim=d_latent,
            hidden_dims=list(encoder_hidden_dims),
            activation=activation,
            dropout=dropout,
        )
        self.decoder = MLP(
            in_dim=d_latent,
            out_dim=d_in,
            hidden_dims=list(decoder_hidden_dims),
            activation=activation,
            dropout=dropout,
        )
        self.rq = RQVAE(
            d=d_latent,
            D=D,
            K=K,
            ema_decay=ema_decay,
            dead_code_threshold=dead_code_threshold,
            init_range=init_range,
            laplace_eps=laplace_eps,
        )

    def forward(self, z: torch.Tensor) -> RQVAEWithEncoderOutput:
        e = self.encoder(z)
        rq_out = self.rq(e)
        z_q_latent = rq_out["z_q"]
        z_q_latent_st = e + (z_q_latent - e).detach()
        z_hat = self.decoder(z_q_latent_st)
        return RQVAEWithEncoderOutput(
            z_hat=z_hat,
            codes=rq_out["codes"],
            z_q_latent=z_q_latent,
            z_q_latent_st=z_q_latent_st,
            e=e,
            quantized_per_level=rq_out["quantized_per_level"],
            residuals_per_level=rq_out["residuals_per_level"],
        )

    def _run_frozen(self, fn):
        """Execute ``fn`` in eval mode, restoring training flag afterwards."""
        was_training = self.training
        self.eval()
        try:
            return fn()
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """Return ``(B, D)`` code indices for ``z``."""
        return self._run_frozen(lambda: self.rq.encode(self.encoder(z)))

    @torch.no_grad()
    def reconstruct(self, codes: torch.Tensor) -> torch.Tensor:
        """Reverse: ``decoder(Σ codebook_d[codes[:, d]])`` in input space."""
        return self._run_frozen(lambda: self.decoder(self.rq.reconstruct(codes)))

    @torch.no_grad()
    def init_kmeans(self, z: torch.Tensor, n_iters: int = 10) -> None:
        """Hierarchical k-means init in latent space (after the current encoder)."""
        self._run_frozen(lambda: self.rq.init_kmeans(self.encoder(z), n_iters=n_iters))

    @torch.no_grad()
    def update_codebooks(
        self,
        z: torch.Tensor,
        reset_dead_codes: bool = True,
    ) -> int:
        """EMA update of inner codebooks based on current encoder output."""
        return self._run_frozen(
            lambda: self.rq.update_codebooks(
                self.encoder(z), reset_dead_codes=reset_dead_codes
            )
        )

    def utilization(self) -> list[float]:
        return self.rq.utilization()

    def codebook_matrices(self) -> torch.Tensor:
        """Stacked codebooks in latent space, shape ``(D, K, d_latent)``."""
        return self.rq.codebook_matrices()
