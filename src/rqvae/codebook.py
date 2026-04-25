"""Single vector-quantization codebook with EMA updates and dead-code reset."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """``K × d`` codebook with EMA update + dead-code reset."""

    codebook: torch.Tensor
    ema_cluster_size: torch.Tensor
    ema_m: torch.Tensor
    _initialized: torch.Tensor

    def __init__(
        self,
        K: int,
        d: int,
        ema_decay: float = 0.99,
        dead_code_threshold: float = 1.0,
        init_range: float = 0.02,
        laplace_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.K = int(K)
        self.d = int(d)
        self.ema_decay = float(ema_decay)
        self.dead_code_threshold = float(dead_code_threshold)
        self.laplace_eps = float(laplace_eps)

        codebook = torch.empty(K, d)
        nn.init.trunc_normal_(
            codebook, std=init_range, a=-2 * init_range, b=2 * init_range
        )
        self.register_buffer("codebook", codebook)
        self.register_buffer("ema_cluster_size", torch.zeros(K))
        self.register_buffer("ema_m", codebook.clone())
        self.register_buffer("_initialized", torch.tensor(False))

    @torch.no_grad()
    def _assign(self, x: torch.Tensor) -> torch.Tensor:
        """Nearest-neighbour code index for each row of ``x``."""
        dists = (
            x.pow(2).sum(dim=-1, keepdim=True)
            - 2 * x @ self.codebook.T
            + self.codebook.pow(2).sum(dim=-1).unsqueeze(0)
        )
        return dists.argmin(dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(quantized, codes)`` where ``quantized[i] = codebook[codes[i]]``."""
        codes = self._assign(x)
        quantized = self.codebook[codes]
        return quantized, codes

    @torch.no_grad()
    def update_ema(self, x: torch.Tensor, codes: torch.Tensor) -> None:
        """EMA update from ``(x, codes)`` assignment (van den Oord 2017, A.1)."""
        one_hot = F.one_hot(codes, num_classes=self.K).to(x.dtype)
        n_k = one_hot.sum(dim=0)
        dw = one_hot.T @ x

        self.ema_cluster_size.mul_(self.ema_decay).add_(n_k, alpha=1.0 - self.ema_decay)
        self.ema_m.mul_(self.ema_decay).add_(dw, alpha=1.0 - self.ema_decay)

        n = self.ema_cluster_size.sum()
        eps = self.laplace_eps
        smoothed = (self.ema_cluster_size + eps) / (n + self.K * eps) * n
        self.codebook.copy_(self.ema_m / smoothed.clamp(min=1e-10).unsqueeze(1))

    @torch.no_grad()
    def init_kmeans(self, x: torch.Tensor, n_iters: int = 10) -> None:
        """Initialise the codebook by k-means on a single batch."""
        B = x.shape[0]
        assert B > 0, "empty batch for k-means init"
        if B < self.K:
            import warnings

            warnings.warn(
                f"init_kmeans: batch size {B} < K={self.K}; centroids will contain "
                f"duplicates and rely on dead-code reset to recover",
                stacklevel=2,
            )

        first_idx = int(torch.randint(0, B, (1,), device=x.device).item())
        centroids = [x[first_idx].clone()]
        for _ in range(self.K - 1):
            C = torch.stack(centroids, dim=0)
            dists = (
                x.pow(2).sum(dim=-1, keepdim=True)
                - 2 * x @ C.T
                + C.pow(2).sum(dim=-1).unsqueeze(0)
            ).clamp(min=0)
            min_dists = dists.min(dim=-1).values
            total = min_dists.sum().item()
            if total <= 0:
                next_idx = int(torch.randint(0, B, (1,), device=x.device).item())
            else:
                probs = min_dists / min_dists.sum()
                next_idx = int(torch.multinomial(probs, 1).item())
            centroids.append(x[next_idx].clone())
        self.codebook.copy_(torch.stack(centroids, dim=0))

        for _ in range(n_iters):
            codes = self._assign(x)
            one_hot = F.one_hot(codes, num_classes=self.K).to(x.dtype)
            n_k = one_hot.sum(dim=0)
            sum_x = one_hot.T @ x
            mask = n_k > 0
            new_centroids = self.codebook.clone()
            new_centroids[mask] = sum_x[mask] / n_k[mask].unsqueeze(1)
            self.codebook.copy_(new_centroids)

        codes = self._assign(x)
        one_hot = F.one_hot(codes, num_classes=self.K).to(x.dtype)
        self.ema_cluster_size.copy_(one_hot.sum(dim=0))
        self.ema_m.copy_(one_hot.T @ x)
        self._initialized.fill_(True)

    @torch.no_grad()
    def reset_dead_codes(self, x: torch.Tensor) -> int:
        """Replace codes with ``ema_cluster_size < threshold`` by random rows of ``x``."""
        dead_mask = self.ema_cluster_size < self.dead_code_threshold
        n_dead = int(dead_mask.sum().item())
        if n_dead == 0:
            return 0
        B = x.shape[0]
        sample_idx = torch.randint(0, B, (n_dead,), device=x.device)
        revived = x[sample_idx]
        self.codebook[dead_mask] = revived
        seed_size = 2.0 * self.dead_code_threshold
        self.ema_cluster_size[dead_mask] = seed_size
        self.ema_m[dead_mask] = revived * seed_size
        return n_dead

    def utilization(self) -> float:
        """Fraction of codes with ``ema_cluster_size >= dead_code_threshold``."""
        active = (self.ema_cluster_size >= self.dead_code_threshold).sum().item()
        return float(active) / self.K
