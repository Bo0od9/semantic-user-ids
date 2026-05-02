"""Training loop for FusionModel."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..sasrec.trainer import TrainerConfig
from ..utils.seed import free_device_memory
from .model import FusionModel

if TYPE_CHECKING:
    from ..logger import WandBWriter

logger = logging.getLogger(__name__)


def _grad_norm_for(params: Iterable[nn.Parameter]) -> float:
    """L2 grad norm over a parameter subset, BEFORE clip_grad_norm_."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    return float(torch.norm(torch.stack([g.norm() for g in grads])).item())


class FusionTrainer:
    def __init__(
        self,
        model: FusionModel,
        loss_fn: nn.Module,
        eval_fn: Callable[[nn.Module], dict[str, float]],
        cfg: TrainerConfig,
        save_dir: Path,
        device: torch.device,
        writer: "WandBWriter | None" = None,
        eval_callback: Callable[[int, dict[str, float]], None] | None = None,
        code_weight_decay: float | None = None,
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

        code_wd = float(
            code_weight_decay if code_weight_decay is not None else cfg.weight_decay
        )
        self.code_weight_decay: float = code_wd

        code_params = [p for p in model.code_head_parameters() if p.requires_grad]
        code_params += [p for p in model.code_source.parameters() if p.requires_grad]
        other_params = [p for p in loss_fn.parameters() if p.requires_grad]
        assert len(code_params) + len(other_params) > 0, (
            "FusionTrainer: no trainable parameters — both model and loss are frozen"
        )
        self.optimizer = torch.optim.Adam(
            [
                {"params": code_params, "weight_decay": code_wd},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=cfg.lr,
        )
        logger.info(
            f"FusionTrainer: 2 param-groups — "
            f"code (n={len(code_params)}, wd={code_wd}), "
            f"other (n={len(other_params)}, wd=0.0); "
            f"cfg.weight_decay={cfg.weight_decay}"
        )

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
        codes = batch["codes"].to(self.device, non_blocking=nb)

        hidden, mask = self.model(items, lengths, codes)
        loss = self.loss_fn(hidden, mask, positives)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {self.step}: {loss.item()}")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        code_proj_grad_norm = _grad_norm_for(self.model.code_proj.parameters())
        code_source_grad_norm = _grad_norm_for(self.model.code_source.parameters())

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for group in self.optimizer.param_groups for p in group["params"]],
            max_norm=self.cfg.grad_clip_norm,
        )
        self.optimizer.step()
        return {
            "loss": float(loss.item()),
            "grad_norm": float(grad_norm.item()),
            "code_proj_grad_norm": code_proj_grad_norm,
            "code_source_grad_norm": code_source_grad_norm,
        }

    @torch.no_grad()
    def _fusion_diagnostics(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Stage-1 W&B diagnostics for the code head (fix_instruction)."""
        was_training = self.model.training
        self.model.eval()
        try:
            nb = self._non_blocking
            codes = batch["codes"].to(self.device, non_blocking=nb)
            code_vec = self.model.code_source(codes)
            contrib = self.model.code_proj(code_vec)
            contrib_norms = contrib.norm(dim=-1)
            out: dict[str, float] = {
                "code_proj_w_norm": float(self.model.code_proj.weight.norm().item()),
                "code_proj_b_norm": float(self.model.code_proj.bias.norm().item()),
                "contrib_norm_mean": float(contrib_norms.mean().item()),
                "contrib_norm_max": float(contrib_norms.max().item()),
            }
            mode = self.model.fusion_mode
            if mode == "film":
                out["film_scale_w_norm"] = float(
                    self.model.film_scale.weight.norm().item()
                )
                out["film_scale_b_norm"] = float(
                    self.model.film_scale.bias.norm().item()
                )
                out["film_shift_w_norm"] = float(
                    self.model.film_shift.weight.norm().item()
                )
                out["film_shift_b_norm"] = float(
                    self.model.film_shift.bias.norm().item()
                )
            elif mode == "gated":
                out["gate_proj_w_norm"] = float(
                    self.model.gate_proj.weight.norm().item()
                )
                out["gate_proj_b_norm"] = float(
                    self.model.gate_proj.bias.norm().item()
                )
                items = batch["items"].to(self.device, non_blocking=nb)
                lengths = batch["lengths"].to(self.device, non_blocking=nb)
                h, _mask = self.model.sasrec(items, lengths)
                code_broadcast = code_vec.unsqueeze(1).expand(
                    h.shape[0], h.shape[1], -1
                )
                gate = torch.sigmoid(
                    self.model.gate_proj(torch.cat([h, code_broadcast], dim=-1))
                )
                out["gate_activation_mean"] = float(gate.mean().item())
                out["gate_activation_max"] = float(gate.max().item())
            return out
        finally:
            if was_training:
                self.model.train()

    def _head_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict for the trainable fusion head — everything except the frozen SASRec."""
        return {
            n: t
            for n, t in self.model.state_dict().items()
            if not n.startswith("sasrec.")
        }

    def _checkpoint(self, name: str) -> Path:
        path = self.save_dir / name
        torch.save(
            {
                "head_state_dict": self._head_state_dict(),
                "loss_state_dict": self.loss_fn.state_dict(),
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
        missing, unexpected = self.model.load_state_dict(
            state["head_state_dict"], strict=False
        )
        non_sasrec_missing = [k for k in missing if not k.startswith("sasrec.")]
        assert not non_sasrec_missing, (
            f"head keys missing on checkpoint reload: {non_sasrec_missing[:5]}... — "
            "checkpoint был записан в другом fusion_mode или повреждён."
        )
        assert not unexpected, (
            f"unexpected keys at checkpoint reload: {unexpected[:5]}... — "
            "новые keys в checkpoint, не покрытые текущей моделью."
        )
        self.loss_fn.load_state_dict(state["loss_state_dict"])
        self.best_metric = float(state["best_metric"])
        self.best_step = int(state["best_step"])

    def _run_eval(self) -> bool:
        free_device_memory(self.device)
        metrics = self.eval_fn(self.model)
        free_device_memory(self.device)
        metric_val = float(metrics.get(self.cfg.tuning_metric, -math.inf))
        improved = metric_val > self.best_metric

        if improved:
            self.best_metric = metric_val
            self.best_step = self.step
            self.no_improve_count = 0
            ckpt_path = self._checkpoint("model_best.pth")
            logger.info(
                f"[step {self.step}] new best {self.cfg.tuning_metric}={metric_val:.5f}"
            )
            if self.writer is not None:
                self.writer.add_checkpoint(str(ckpt_path), str(self.save_dir))
        else:
            self.no_improve_count += 1
            logger.info(
                f"[step {self.step}] {self.cfg.tuning_metric}={metric_val:.5f} "
                f"(best={self.best_metric:.5f} @ step {self.best_step}, "
                f"no_improve={self.no_improve_count}/{self.cfg.early_stopping_patience})"
            )

        if self.writer is not None:
            self.writer.set_step(self.step, mode="val")
            self.writer.add_scalars({**metrics, "best_metric": self.best_metric})

        if self.eval_callback is not None:
            self.eval_callback(self.step, metrics)

        return self.no_improve_count >= self.cfg.early_stopping_patience

    def fit(self, train_loader: DataLoader) -> None:
        for epoch in range(self.cfg.epochs):
            self.epoch = epoch
            for batch in train_loader:
                step_metrics = self._train_step(batch)
                self.step += 1

                if self.step % self.cfg.log_every == 0:
                    stats = self.loss_fn.stats()
                    diagnostics = self._fusion_diagnostics(batch)
                    logger.info(
                        f"[epoch {epoch + 1}/{self.cfg.epochs} step {self.step}] "
                        f"loss={step_metrics['loss']:.4f} "
                        f"tau={stats['tau']:.4f} "
                        f"grad_norm={step_metrics['grad_norm']:.3f} "
                        f"code_proj_grad={step_metrics['code_proj_grad_norm']:.3e} "
                        f"code_source_grad={step_metrics['code_source_grad_norm']:.3e} "
                        f"code_proj_w_norm={diagnostics['code_proj_w_norm']:.3e} "
                        f"contrib_mean={diagnostics['contrib_norm_mean']:.3e}"
                    )
                    if self.writer is not None:
                        self.writer.set_step(self.step, mode="train")
                        scalars: dict[str, float] = {
                            "loss": step_metrics["loss"],
                            "grad_norm": step_metrics["grad_norm"],
                            "tau": stats["tau"],
                            "log_tau": stats["log_tau"],
                            "fusion/code_proj_grad_norm": step_metrics["code_proj_grad_norm"],
                            "fusion/code_source_grad_norm": step_metrics["code_source_grad_norm"],
                        }
                        for k, v in diagnostics.items():
                            scalars[f"fusion/{k}"] = v
                        self.writer.add_scalars(scalars)

                if self.cfg.eval_every > 0 and self.step % self.cfg.eval_every == 0:
                    if self._run_eval():
                        logger.info(f"[step {self.step}] early stopping")
                        self._load_checkpoint("model_best.pth")
                        return

            if self.cfg.eval_every <= 0:
                if self._run_eval():
                    logger.info(f"[epoch {epoch + 1}] early stopping")
                    self._load_checkpoint("model_best.pth")
                    return

        self._run_eval()
        best_path = self.save_dir / "model_best.pth"
        assert best_path.exists(), (
            f"{best_path} was not created during training — no eval run yielded "
            f"a finite '{self.cfg.tuning_metric}' better than -inf."
        )
        self._load_checkpoint("model_best.pth")
