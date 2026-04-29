"""Adam-based trainer for the TIGER-style RQ-VAE."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader

from .loss import aggregate_loss
from .tiger_rqvae import TigerRQVAE

if TYPE_CHECKING:
    from src.logger import WandBWriter


logger = logging.getLogger(__name__)


@dataclass
class TigerTrainerConfig:
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    log_every: int = 50
    eval_every_epochs: int = 1
    early_stopping_patience: int = 10
    gumbel_temperature: float = 1.0
    grad_clip: float = 1.0


class TigerTrainer:
    def __init__(
        self,
        model: TigerRQVAE,
        cfg: TigerTrainerConfig,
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

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        self.best_val_recon: float = math.inf
        self.best_step: int = 0
        self.no_improve_count: int = 0
        self.step: int = 0
        self.epoch: int = 0


    def _train_step(self, x: torch.Tensor) -> dict[str, float]:
        x = x.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        out = self.model(x, gumbel_t=self.cfg.gumbel_temperature)
        comp = aggregate_loss(out.x_hat, x, out.quantize_loss_per_level)
        comp.total.backward()
        if self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        scalars: dict[str, float] = {
            "loss/total": float(comp.total.item()),
            "loss/recon": float(comp.reconstruction.item()),
            "loss/quantize": float(comp.quantize_total.item()),
        }
        for i, q in enumerate(comp.quantize_per_level):
            scalars[f"loss/quantize_level_{i}"] = float(q.item())
        for i, util in enumerate(self.model.utilization(out.codes.detach())):
            scalars[f"util/level_{i}"] = util
        return scalars

    @torch.no_grad()
    def _run_val(self, val_loader: DataLoader) -> tuple[float, list[float]]:
        """Return ``(mean recon_mse, per-level utilization)`` over the full val set."""
        recon_sum = 0.0
        n = 0
        all_codes: list[torch.Tensor] = []
        for x in val_loader:
            x = x.to(self.device)
            out = self.model(x, gumbel_t=self.cfg.gumbel_temperature)
            recon_sum += ((out.x_hat - x) ** 2).mean().item() * x.shape[0]
            n += x.shape[0]
            all_codes.append(out.codes.detach())
        codes_cat = torch.cat(all_codes, dim=0)
        utils = self.model.utilization(codes_cat)
        return recon_sum / max(n, 1), utils

    def _checkpoint(self, name: str) -> Path:
        p = self.save_dir / name
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_val_recon": self.best_val_recon,
                "best_step": self.best_step,
                "step": self.step,
                "epoch": self.epoch,
            },
            p,
        )
        return p

    def _load_checkpoint(self, name: str) -> None:
        state = torch.load(self.save_dir / name, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model_state_dict"])
        self.best_val_recon = float(state["best_val_recon"])
        self.best_step = int(state["best_step"])


    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> None:
        self.model.train()
        first_batch = next(iter(train_loader)).to(self.device)
        with torch.no_grad():
            _ = self.model(first_batch, gumbel_t=self.cfg.gumbel_temperature)
        logger.info(f"k-means init prepared on first batch (size={first_batch.shape[0]})")

        self.no_improve_count = 0
        self.best_val_recon = math.inf
        self.best_step = 0

        for epoch in range(self.cfg.epochs):
            self.epoch = epoch
            self.model.train()
            for batch in train_loader:
                step_scalars = self._train_step(batch)
                self.step += 1
                if self.step % self.cfg.log_every == 0:
                    util_str = ", ".join(
                        f"l{i}={step_scalars.get(f'util/level_{i}', float('nan')):.3f}"
                        for i in range(self.model.D)
                    )
                    logger.info(
                        f"[epoch {epoch + 1}/{self.cfg.epochs} step {self.step}] "
                        f"loss={step_scalars['loss/total']:.5f} "
                        f"recon={step_scalars['loss/recon']:.5f} "
                        f"qz={step_scalars['loss/quantize']:.5f} "
                        f"util={util_str}"
                    )
                    if self.writer is not None:
                        self.writer.set_step(self.step, mode="train")
                        self.writer.add_scalars(step_scalars)

            if val_loader is not None and (epoch + 1) % self.cfg.eval_every_epochs == 0:
                self.model.eval()
                val_recon, val_utils = self._run_val(val_loader)
                improved = val_recon < self.best_val_recon
                if improved:
                    self.best_val_recon = val_recon
                    self.best_step = self.step
                    self.no_improve_count = 0
                    self._checkpoint("model_best.pth")
                    logger.info(
                        f"[epoch {epoch + 1}] new best val_recon={val_recon:.5f} "
                        f"util_full={['%.3f' % u for u in val_utils]}"
                    )
                else:
                    self.no_improve_count += 1
                    logger.info(
                        f"[epoch {epoch + 1}] val_recon={val_recon:.5f} "
                        f"(best={self.best_val_recon:.5f}, "
                        f"no_improve={self.no_improve_count}) "
                        f"util_full={['%.3f' % u for u in val_utils]}"
                    )
                if self.writer is not None:
                    self.writer.set_step(self.step, mode="val")
                    val_scalars = {
                        "val/recon": val_recon,
                        "val/best_recon": self.best_val_recon,
                    }
                    for i, u in enumerate(val_utils):
                        val_scalars[f"val/util_level_{i}"] = u
                    self.writer.add_scalars(val_scalars)
                if (
                    self.cfg.early_stopping_patience > 0
                    and self.no_improve_count >= self.cfg.early_stopping_patience
                ):
                    logger.info(f"[epoch {epoch + 1}] early stopping")
                    break
            else:
                self.best_step = self.step
                self._checkpoint("model_best.pth")

        best = self.save_dir / "model_best.pth"
        assert best.exists(), f"{best} не появился — обучение провалилось"
        self._load_checkpoint("model_best.pth")
