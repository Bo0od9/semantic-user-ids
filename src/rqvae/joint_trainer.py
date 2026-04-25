"""Training loop for ``JointSASRecRQVAE``."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.seed import free_device_memory
from .joint_model import JointSASRecRQVAE
from .loss import compute_rqvae_with_encoder_loss

if TYPE_CHECKING:
    from ..logger import WandBWriter

logger = logging.getLogger(__name__)


@dataclass
class JointTrainerConfig:
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-2
    lr_backbone: float | None = None
    weight_decay_backbone: float | None = None
    grad_clip_norm: float = 1.0
    log_every: int = 50
    eval_every: int = 500
    early_stopping_patience: int = 3
    tuning_metric: str = "ndcg@10"

    commitment_cost: float = 0.25
    lambda_rec: float = 1.0
    min_utilization: float = 0.5
    dead_code_reset_every: int = 1
    kmeans_init: bool = True
    kmeans_n_iters: int = 20


class JointTrainer:
    """Joint trainer for encoder + decoder + fusion head; EMA codebooks."""

    def __init__(
        self,
        model: JointSASRecRQVAE,
        loss_fn: nn.Module,
        eval_fn: Callable[[nn.Module], dict[str, float]],
        cfg: JointTrainerConfig,
        save_dir: Path,
        device: torch.device,
        writer: "WandBWriter | None" = None,
        eval_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.eval_fn = eval_fn
        self.cfg = cfg
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.writer = writer
        self.eval_callback = eval_callback
        self._non_blocking = device.type == "cuda"

        backbone_params: list[torch.nn.Parameter] = []
        if not model.freeze_sasrec:
            backbone_params = [p for p in model.sasrec.parameters() if p.requires_grad]
        head_params: list[torch.nn.Parameter] = []
        head_params += [p for p in model.rqvae.parameters() if p.requires_grad]
        head_params += [p for p in model.code_proj.parameters() if p.requires_grad]
        head_params += [p for p in loss_fn.parameters() if p.requires_grad]
        assert len(backbone_params) + len(head_params) > 0, (
            "JointTrainer: no trainable parameters"
        )
        lr_backbone = cfg.lr if cfg.lr_backbone is None else cfg.lr_backbone
        wd_backbone = (
            cfg.weight_decay if cfg.weight_decay_backbone is None else cfg.weight_decay_backbone
        )
        param_groups: list[dict] = [
            {"params": head_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}
        ]
        if backbone_params:
            param_groups.append(
                {"params": backbone_params, "lr": lr_backbone, "weight_decay": wd_backbone}
            )
        self.optimizer = torch.optim.Adam(param_groups)

        self.best_metric: float = -math.inf
        self.best_step: int = 0
        self.no_improve_count: int = 0
        self.step: int = 0
        self.epoch: int = 0

    def _train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        self.model.train()
        nb = self._non_blocking
        items = batch["items"].to(self.device, non_blocking=nb)
        positives = batch["positives"].to(self.device, non_blocking=nb)
        lengths = batch["lengths"].to(self.device, non_blocking=nb)
        z = batch["codes"].to(self.device, non_blocking=nb)

        out = self.model.forward_train(items, lengths, z)
        recsys = self.loss_fn(out["fused"], out["mask"], positives)

        rq_loss = compute_rqvae_with_encoder_loss(
            z=z,
            z_hat=out["z_hat"],
            quantized_per_level=out["quantized_per_level"],
            residuals_per_level=out["residuals_per_level"],
            commitment_cost=self.cfg.commitment_cost,
        )
        recon = rq_loss["recon"]
        commit = rq_loss["commit"]

        total = recon + self.cfg.commitment_cost * commit + self.cfg.lambda_rec * recsys

        if not torch.isfinite(total):
            raise RuntimeError(
                f"non-finite total loss at step {self.step}: "
                f"recon={float(recon.item())}, commit={float(commit.item())}, "
                f"recsys={float(recsys.item())}"
            )

        self.optimizer.zero_grad(set_to_none=True)
        total.backward()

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
        n_reset = self.model.rqvae.update_codebooks(z, reset_dead_codes=do_reset)

        return {
            "total": float(total.item()),
            "recon": float(recon.item()),
            "commit": float(commit.item()),
            "recsys": float(recsys.item()),
            "grad_norm": grad_norm_val,
            "n_reset": float(n_reset),
        }

    def _checkpoint(self, name: str) -> Path:
        path = self.save_dir / name
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "rqvae_state_dict": self.model.rqvae.state_dict(),
                "rq_state_dict": self.model.rqvae.rq.state_dict(),
                "code_proj_state_dict": self.model.code_proj.state_dict(),
                "loss_state_dict": self.loss_fn.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_metric": self.best_metric,
                "best_step": self.best_step,
                "step": self.step,
                "epoch": self.epoch,
            },
            path,
        )
        return path

    def _load_checkpoint(self, name: str) -> None:
        path = self.save_dir / name
        if not path.exists():
            logger.warning(f"checkpoint {path} does not exist")
            return
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model_state_dict"])
        self.loss_fn.load_state_dict(state["loss_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.best_metric = float(state["best_metric"])
        self.best_step = int(state["best_step"])

    def _run_eval(self) -> bool:
        free_device_memory(self.device)
        metrics = self.eval_fn(self.model)
        free_device_memory(self.device)
        metric_val = float(metrics.get(self.cfg.tuning_metric, -math.inf))
        improved = metric_val > self.best_metric

        util = self.model.rqvae.utilization()

        if improved:
            self.best_metric = metric_val
            self.best_step = self.step
            self.no_improve_count = 0
            ckpt_path = self._checkpoint("model_best.pth")
            logger.info(
                f"[step {self.step}] new best {self.cfg.tuning_metric}={metric_val:.5f} "
                f"util={['%.2f' % u for u in util]}"
            )
            if self.writer is not None:
                self.writer.add_checkpoint(str(ckpt_path), str(self.save_dir))
        else:
            self.no_improve_count += 1
            logger.info(
                f"[step {self.step}] {self.cfg.tuning_metric}={metric_val:.5f} "
                f"(best={self.best_metric:.5f} @ step {self.best_step}, "
                f"no_improve={self.no_improve_count}/{self.cfg.early_stopping_patience}) "
                f"util={['%.2f' % u for u in util]}"
            )

        if self.writer is not None:
            self.writer.set_step(self.step, mode="val")
            scalars = {**metrics, "best_metric": self.best_metric}
            for i, u in enumerate(util):
                scalars[f"util/level_{i}"] = u
            self.writer.add_scalars(scalars)

        if self.eval_callback is not None:
            self.eval_callback(self.step, metrics)

        return (
            self.cfg.early_stopping_patience > 0
            and self.no_improve_count >= self.cfg.early_stopping_patience
        )

    def fit(self, train_loader: DataLoader) -> None:
        already_initialized = all(
            bool(vq._initialized.item()) for vq in self.model.rqvae.rq._vqs()
        )
        if self.cfg.kmeans_init and not already_initialized:
            first_batch = next(iter(train_loader))
            z0 = first_batch["codes"].to(self.device).float()
            self.model.rqvae.init_kmeans(z0, n_iters=self.cfg.kmeans_n_iters)
            logger.info(
                f"k-means init done in latent space on first batch (size={z0.shape[0]})"
            )

        self._checkpoint("model_best.pth")

        for epoch in range(self.cfg.epochs):
            self.epoch = epoch
            for batch in train_loader:
                step_metrics = self._train_step(batch)
                self.step += 1

                if self.step % self.cfg.log_every == 0:
                    tau = self.loss_fn.stats()["tau"]
                    util = self.model.rqvae.utilization()
                    logger.info(
                        f"[epoch {epoch + 1}/{self.cfg.epochs} step {self.step}] "
                        f"total={step_metrics['total']:.4f} "
                        f"recon={step_metrics['recon']:.4f} "
                        f"commit={step_metrics['commit']:.4f} "
                        f"recsys={step_metrics['recsys']:.4f} "
                        f"tau={tau:.4f} "
                        f"grad_norm={step_metrics['grad_norm']:.3f} "
                        f"util={['%.2f' % u for u in util]} "
                        f"n_reset={int(step_metrics['n_reset'])}"
                    )
                    if self.writer is not None:
                        self.writer.set_step(self.step, mode="train")
                        scalars = {
                            "total": step_metrics["total"],
                            "recon": step_metrics["recon"],
                            "commit": step_metrics["commit"],
                            "recsys": step_metrics["recsys"],
                            "grad_norm": step_metrics["grad_norm"],
                            "n_reset": step_metrics["n_reset"],
                            "tau": tau,
                        }
                        for i, u in enumerate(util):
                            scalars[f"util/level_{i}"] = u
                        self.writer.add_scalars(scalars)

                if self.cfg.eval_every > 0 and self.step % self.cfg.eval_every == 0:
                    if self._run_eval():
                        logger.info(f"[step {self.step}] early stopping")
                        self._load_checkpoint("model_best.pth")
                        self._warn_low_utilization()
                        return

            if self.cfg.eval_every <= 0:
                if self._run_eval():
                    logger.info(f"[epoch {epoch + 1}] early stopping")
                    self._load_checkpoint("model_best.pth")
                    self._warn_low_utilization()
                    return

            free_device_memory(self.device)

        self._run_eval()
        best_path = self.save_dir / "model_best.pth"
        assert best_path.exists(), (
            f"{best_path} was not created during training — no eval run yielded "
            f"a finite '{self.cfg.tuning_metric}' better than -inf."
        )
        self._load_checkpoint("model_best.pth")
        self._warn_low_utilization()

    def _warn_low_utilization(self) -> None:
        final_util = self.model.rqvae.utilization()
        below = [i for i, u in enumerate(final_util) if u < self.cfg.min_utilization]
        if below:
            logger.warning(
                f"codebook utilization below {self.cfg.min_utilization} on levels "
                f"{below}: {[final_util[i] for i in below]}"
            )
