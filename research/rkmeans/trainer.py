"""Layer-wise training for ``RKMeansQuantizer``."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans

from research.semantic_ids.preprocess import Whitening

from .model import RKMeansQuantizer

logger = logging.getLogger(__name__)


@dataclass
class RKMeansTrainerConfig:
    seed: int = 42
    n_init: int = 3
    max_iter: int = 100
    whitening_eps: float = 1.0e-5
    whitening_mode: str = "zca"
    log_every_level: bool = True


@dataclass
class RKMeansFitResult:
    """Return value of ``fit_rkmeans`` — everything needed for metrics.json."""

    final_recon_mse: float
    per_level_utilization: list[float]
    per_level_inertia: list[float]
    per_level_residual_energy: list[float]
    n_train: int
    D: int
    Ks: list[int]


def _kmeans_fit_level(
    X: np.ndarray, K: int, seed: int, n_init: int, max_iter: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run sklearn KMeans; return ``(centroids, labels, inertia)``."""
    km = KMeans(
        n_clusters=K,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        random_state=seed,
        algorithm="lloyd",
    )
    km.fit(X)
    return (
        km.cluster_centers_.astype(np.float64),
        km.labels_.astype(np.int64),
        float(km.inertia_),
    )


def fit_rkmeans(
    model: RKMeansQuantizer,
    X_train: np.ndarray,
    cfg: RKMeansTrainerConfig,
) -> RKMeansFitResult:
    """Train ``model`` layer-wise on ``X_train`` ``(N, d)``."""
    X = np.ascontiguousarray(X_train.astype(np.float64, copy=False))
    n, d = X.shape
    assert d == model.d, f"X.shape[1]={d} != model.d={model.d}"
    assert model.D > 0 and len(model.Ks) == model.D

    residual = X.copy()
    per_level_util: list[float] = []
    per_level_inertia: list[float] = []
    per_level_residual_energy: list[float] = []

    for level in range(model.D):
        K_l = model.Ks[level]
        per_level_residual_energy.append(float((residual ** 2).sum(axis=-1).mean()))

        if model.decorrelate:
            w = Whitening.fit(residual, mode=cfg.whitening_mode, eps=cfg.whitening_eps)
            assignment_X = w.transform(residual).astype(np.float64)
            with torch.no_grad():
                model.means[level] = torch.from_numpy(w.mean.astype(np.float32))
                model.A[level] = torch.from_numpy(w.A.astype(np.float32))
                model.A_inv[level] = torch.from_numpy(w.A_inv.astype(np.float32))
        else:
            assignment_X = residual
            w = None

        centroids_assign, labels, inertia = _kmeans_fit_level(
            assignment_X,
            K=K_l,
            seed=cfg.seed + level,
            n_init=cfg.n_init,
            max_iter=cfg.max_iter,
        )
        per_level_inertia.append(inertia)

        n_used = int(len({int(x) for x in labels}))
        util = n_used / K_l
        per_level_util.append(util)

        with torch.no_grad():
            model._level_codebook(level).copy_(torch.from_numpy(centroids_assign.astype(np.float32)))

        q_assignment = centroids_assign[labels]
        if w is not None:
            q_input = w.inverse(q_assignment).astype(np.float64)
        else:
            q_input = q_assignment
        residual = residual - q_input

        if cfg.log_every_level:
            logger.info(
                f"level {level}: K={K_l} used={n_used} util={util:.3f} "
                f"inertia={inertia:.4f} residual_energy={per_level_residual_energy[-1]:.4f}"
            )

    final_recon_mse = float((residual ** 2).mean())
    model.mark_fitted()

    return RKMeansFitResult(
        final_recon_mse=final_recon_mse,
        per_level_utilization=per_level_util,
        per_level_inertia=per_level_inertia,
        per_level_residual_energy=per_level_residual_energy,
        n_train=int(n),
        D=model.D,
        Ks=list(model.Ks),
    )
