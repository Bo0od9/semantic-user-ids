"""Training loop for ``RQVAEWithEncoder`` — hybrid SGD + EMA."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.seed import free_device_memory
from .loss import compute_rqvae_with_encoder_loss
from .model_with_encoder import RQVAEWithEncoder

if TYPE_CHECKING:
    from ..logger import WandBWriter

logger = logging.getLogger(__name__)


@dataclass
class EncoderTrainerConfig:
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    commitment_cost: float = 0.25
    kmeans_init: bool = True
    kmeans_n_iters: int = 10
    log_every: int = 50
    early_stopping_patience: int = 5
    min_utilization: float = 0.5
    dead_code_reset_every: int = 1


class RQVAEWithEncoderTrainer:
    def __init__(
        self,
        model: RQVAEWithEncoder,
        cfg: EncoderTrainerConfig,
        save_dir: Path,
        device: torch.device,
        writer: "WandBWriter | None" = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.writer = writer

        trainable = list(model.encoder.parameters()) + list(model.decoder.parameters())
        self.optimizer = torch.optim.Adam(
            trainable, lr=cfg.lr, weight_decay=cfg.weight_decay
        )

        self.best_val_recon: float = math.inf
        self.best_step: int = 0
        self.no_improve_count: int = 0
        self.step: int = 0
        self.epoch: int = 0

    def _train_step(self, z: torch.Tensor) -> dict[str, float]:
        self.model.train()
        out = self.model(z)
        loss = compute_rqvae_with_encoder_loss(
            z=z,
            z_hat=out["z_hat"],
            quantized_per_level=out["quantized_per_level"],
            residuals_per_level=out["residuals_per_level"],
            commitment_cost=self.cfg.commitment_cost,
        )

        if not torch.isfinite(loss["total"]):
            raise RuntimeError(
                f"non-finite loss at step {self.step}: {loss['total'].item()}"
            )

        self.optimizer.zero_grad(set_to_none=True)
        loss["total"].backward()

        grad_norm_val = float("nan")
        if self.cfg.grad_clip_norm > 0:
            gn = nn.utils.clip_grad_norm_(
                [p for g in self.optimizer.param_groups for p in g["params"]],
                max_norm=self.cfg.grad_clip_norm,
            )
            grad_norm_val = float(gn.item())
        self.optimizer.step()

        do_reset = (
            self.cfg.dead_code_reset_every > 0
            and (self.step + 1) % self.cfg.dead_code_reset_every == 0
        )
        n_reset = self.model.update_codebooks(z, reset_dead_codes=do_reset)

        return {
            "recon": float(loss["recon"].item()),
            "commit": float(loss["commit"].item()),
            "codebook_mirror": float(loss["codebook_mirror"].item()),
            "total": float(loss["total"].item()),
            "grad_norm": grad_norm_val,
            "n_reset": float(n_reset),
        }

    @torch.no_grad()
    def _run_val(self, val_loader: DataLoader) -> float:
        was_training = self.model.training
        self.model.eval()
        try:
            recon_sum = 0.0
            n = 0
            for batch in val_loader:
                z = batch["vecs"].to(self.device)
                out = self.model(z)
                recon_sum += ((out["z_hat"] - z) ** 2).mean().item() * z.shape[0]
                n += z.shape[0]
            return recon_sum / max(n, 1)
        finally:
            self.model.train(was_training)

    def _checkpoint(self, name: str) -> Path:
        path = self.save_dir / name
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_val_recon": self.best_val_recon,
                "best_step": self.best_step,
                "step": self.step,
                "epoch": self.epoch,
            },
            path,
        )
        return path

    def _load_checkpoint(self, name: str) -> None:
        path = self.save_dir / name
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.best_val_recon = float(state["best_val_recon"])
        self.best_step = int(state["best_step"])

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> None:
        already_initialized = all(
            bool(vq._initialized.item()) for vq in self.model.rq._vqs()
        )
        if self.cfg.kmeans_init and not already_initialized:
            first_batch = next(iter(train_loader))
            self.model.init_kmeans(
                first_batch["vecs"].to(self.device),
                n_iters=self.cfg.kmeans_n_iters,
            )
            logger.info(
                f"k-means init done in latent space on first batch "
                f"(size={first_batch['vecs'].shape[0]})"
            )

        self.no_improve_count = 0
        self.best_val_recon = math.inf
        self.best_step = 0

        self._checkpoint("model_best.pth")

        for epoch in range(self.cfg.epochs):
            self.epoch = epoch
            for batch in train_loader:
                z = batch["vecs"].to(self.device)
                step_metrics = self._train_step(z)
                self.step += 1

                if self.step % self.cfg.log_every == 0:
                    util = self.model.utilization()
                    logger.info(
                        f"[epoch {epoch + 1}/{self.cfg.epochs} step {self.step}] "
                        f"recon={step_metrics['recon']:.4f} "
                        f"commit={step_metrics['commit']:.4f} "
                        f"grad_norm={step_metrics['grad_norm']:.3f} "
                        f"util={['%.2f' % u for u in util]} "
                        f"n_reset={int(step_metrics['n_reset'])}"
                    )
                    if self.writer is not None:
                        self.writer.set_step(self.step, mode="train")
                        scalars = dict(step_metrics)
                        for i, u in enumerate(util):
                            scalars[f"util/level_{i}"] = u
                        self.writer.add_scalars(scalars)

            if val_loader is not None:
                val_recon = self._run_val(val_loader)
                improved = val_recon < self.best_val_recon
                if improved:
                    self.best_val_recon = val_recon
                    self.best_step = self.step
                    self.no_improve_count = 0
                    self._checkpoint("model_best.pth")
                    logger.info(
                        f"[epoch {epoch + 1}] new best val_recon={val_recon:.5f}"
                    )
                else:
                    self.no_improve_count += 1
                    logger.info(
                        f"[epoch {epoch + 1}] val_recon={val_recon:.5f} "
                        f"(best={self.best_val_recon:.5f}, "
                        f"no_improve={self.no_improve_count})"
                    )
                if self.writer is not None:
                    self.writer.set_step(self.step, mode="val")
                    self.writer.add_scalars(
                        {
                            "val_recon": val_recon,
                            "best_val_recon": self.best_val_recon,
                        }
                    )
                if (
                    self.cfg.early_stopping_patience > 0
                    and self.no_improve_count >= self.cfg.early_stopping_patience
                ):
                    logger.info(f"[epoch {epoch + 1}] early stopping")
                    break
            else:
                self.best_step = self.step
                self._checkpoint("model_best.pth")

            free_device_memory(self.device)

        final_util = self.model.utilization()
        below = [i for i, u in enumerate(final_util) if u < self.cfg.min_utilization]
        if below:
            logger.warning(
                f"codebook utilization below {self.cfg.min_utilization} "
                f"on levels {below}: {[final_util[i] for i in below]}"
            )

        best_path = self.save_dir / "model_best.pth"
        assert best_path.exists(), (
            f"{best_path} was not created — training produced no eligible checkpoint"
        )
        self._load_checkpoint("model_best.pth")
