"""Training loop for weak models."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..utils.seed import free_device_memory

logger = logging.getLogger(__name__)


@dataclass
class WeakTrainerConfig:
    epochs: int
    lr: float
    weight_decay: float
    grad_clip_norm: float
    eval_every: int
    early_stopping_patience: int
    tuning_metric: str
    log_every: int
    loss_kind: str = "sampled_softmax"
    neumf_n_neg: int = 64


class WeakTrainer:
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module | None,
        eval_fn: Callable[[nn.Module], dict[str, float]],
        cfg: WeakTrainerConfig,
        save_dir: Path,
        device: torch.device,
        n_items: int | None = None,
        user_positives_csr: sp.csr_matrix | None = None,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.eval_fn = eval_fn
        self.cfg = cfg
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.n_items = n_items
        self._non_blocking = device.type == "cuda"
        self._user_positives_csr = user_positives_csr

        trainable = [p for p in model.parameters() if p.requires_grad]
        if loss_fn is not None:
            trainable += [p for p in loss_fn.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(
            trainable, lr=cfg.lr, weight_decay=cfg.weight_decay
        )

        self.best_metric: float = -math.inf
        self.best_step: int = 0
        self.no_improve_count: int = 0
        self.step: int = 0
        self.epoch: int = 0

    def _step_sampled_softmax(self, batch: dict[str, torch.Tensor]) -> tuple[float, float]:
        self.model.train()
        nb = self._non_blocking
        items = batch["items"].to(self.device, non_blocking=nb)
        positives = batch["positives"].to(self.device, non_blocking=nb)
        lengths = batch["lengths"].to(self.device, non_blocking=nb)
        user_idx = batch["user_idx"].to(self.device, non_blocking=nb)
        codes = batch["codes"].to(self.device, non_blocking=nb)

        hidden, mask = self.model(items, lengths, user_idx, codes)
        loss = self.loss_fn(hidden, mask, positives)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {self.step}: {loss.item()}")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for g in self.optimizer.param_groups for p in g["params"]],
            max_norm=self.cfg.grad_clip_norm,
        )
        self.optimizer.step()
        return float(loss.item()), float(grad_norm.item())

    def _resample_negs_against_user_positives(
        self, negs: torch.Tensor, u_flat: torch.Tensor
    ) -> torch.Tensor:
        """Per-user rejection-resample of NeuMF negatives."""
        if self._user_positives_csr is None or negs.numel() == 0:
            return negs
        n_pos, k = negs.shape
        negs_np = negs.detach().cpu().numpy().copy()
        u_np = u_flat.detach().cpu().numpy()
        indptr = self._user_positives_csr.indptr
        indices = self._user_positives_csr.indices
        for _ in range(5):
            collide = np.zeros((n_pos, k), dtype=bool)
            for row in range(n_pos):
                uid_idx = int(u_np[row])
                pos_items = indices[indptr[uid_idx]:indptr[uid_idx + 1]]
                if pos_items.size > 0:
                    collide[row] = np.isin(negs_np[row], pos_items)
            if not collide.any():
                break
            n_re = int(collide.sum())
            negs_np[collide] = np.random.randint(
                0, self.n_items, size=n_re, dtype=np.int64
            )
        return torch.from_numpy(negs_np).to(self.device)

    def _step_neumf(self, batch: dict[str, torch.Tensor]) -> tuple[float, float]:
        self.model.train()
        nb = self._non_blocking
        positives = batch["positives"].to(self.device, non_blocking=nb)
        lengths = batch["lengths"].to(self.device, non_blocking=nb)
        user_idx = batch["user_idx"].to(self.device, non_blocking=nb)
        codes = batch["codes"].to(self.device, non_blocking=nb)

        sample_idx = torch.repeat_interleave(
            torch.arange(user_idx.shape[0], device=self.device), lengths
        )
        u_flat = user_idx[sample_idx]
        c_flat = codes[sample_idx]
        n_pos = int(positives.shape[0])
        assert n_pos == int(lengths.sum().item())

        MAX_POS = 4096
        if n_pos > MAX_POS:
            keep = torch.randperm(n_pos, device=self.device)[:MAX_POS]
            u_flat = u_flat[keep]
            c_flat = c_flat[keep]
            positives = positives[keep]
            n_pos = MAX_POS

        k = int(self.cfg.neumf_n_neg)
        negs = torch.randint(
            0, self.n_items, (n_pos, k), device=self.device, dtype=torch.long
        )
        negs = self._resample_negs_against_user_positives(negs, u_flat)

        pair_items = torch.cat([positives.unsqueeze(-1), negs], dim=-1)
        logits = self.model.score(u_flat, pair_items, c_flat)
        labels = torch.zeros(n_pos, dtype=torch.long, device=self.device)
        loss = F.cross_entropy(logits, labels)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for g in self.optimizer.param_groups for p in g["params"]],
            max_norm=self.cfg.grad_clip_norm,
        )
        self.optimizer.step()
        return float(loss.item()), float(grad_norm.item())

    def _train_step(self, batch: dict[str, torch.Tensor]) -> tuple[float, float]:
        if self.cfg.loss_kind == "sampled_softmax":
            return self._step_sampled_softmax(batch)
        if self.cfg.loss_kind == "neumf_bce":
            return self._step_neumf(batch)
        raise ValueError(f"Unknown loss_kind {self.cfg.loss_kind!r}")

    def _checkpoint(self) -> Path:
        path = self.save_dir / "model_best.pth"
        state = {
            "model_state_dict": self.model.state_dict(),
            "best_metric": self.best_metric,
            "best_step": self.best_step,
            "step": self.step,
            "epoch": self.epoch,
        }
        if self.loss_fn is not None:
            state["loss_state_dict"] = self.loss_fn.state_dict()
        torch.save(state, path)
        return path

    def _reload(self) -> None:
        path = self.save_dir / "model_best.pth"
        if not path.exists():
            return
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model_state_dict"])
        if self.loss_fn is not None and "loss_state_dict" in state:
            self.loss_fn.load_state_dict(state["loss_state_dict"])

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
            self._checkpoint()
            logger.info(
                f"[step {self.step}] new best {self.cfg.tuning_metric}={metric_val:.5f}"
            )
        else:
            self.no_improve_count += 1
            logger.info(
                f"[step {self.step}] {self.cfg.tuning_metric}={metric_val:.5f} "
                f"(best={self.best_metric:.5f} @ step {self.best_step}, "
                f"no_improve={self.no_improve_count}/{self.cfg.early_stopping_patience})"
            )

        return self.no_improve_count >= self.cfg.early_stopping_patience

    def fit(self, train_loader: DataLoader) -> None:
        for epoch in range(self.cfg.epochs):
            self.epoch = epoch
            for batch in train_loader:
                loss_val, grad_norm = self._train_step(batch)
                self.step += 1

                if self.step % self.cfg.log_every == 0:
                    logger.info(
                        f"[epoch {epoch + 1}/{self.cfg.epochs} step {self.step}] "
                        f"loss={loss_val:.4f} grad_norm={grad_norm:.3f}"
                    )
                if self.cfg.eval_every > 0 and self.step % self.cfg.eval_every == 0:
                    if self._run_eval():
                        logger.info(f"[step {self.step}] early stopping")
                        self._reload()
                        return

            if self.cfg.eval_every <= 0:
                if self._run_eval():
                    logger.info(f"[epoch {epoch + 1}] early stopping")
                    self._reload()
                    return

        self._run_eval()
        self._reload()
