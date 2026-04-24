"""PCA on ``z_u^content``: fit / project / reconstruct and artifact saving."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PCAResult:
    """Result of fit_pca plus an optional projector."""

    mean: np.ndarray
    components: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    n_train: int = 0
    d_model: int = 0

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    def cumulative_variance(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio)

    def components_for_variance(self, frac: float) -> int:
        """Smallest k for which cumulative variance fraction is at least ``frac``."""
        cum = self.cumulative_variance()
        idx = int(np.searchsorted(cum, frac, side="left"))
        return min(idx + 1, self.n_components)

    def as_metadata(self) -> dict:
        return {
            "n_components": self.n_components,
            "d_model": self.d_model,
            "n_train": self.n_train,
            "explained_variance_ratio_first5": [
                float(x) for x in self.explained_variance_ratio[:5]
            ],
            "cumulative_variance_at_k": {
                str(k): float(self.cumulative_variance()[min(k - 1, self.n_components - 1)])
                for k in (1, 2, 4, 8, 16, 32, 64, self.n_components)
                if k <= self.n_components
            },
            "k_for_variance_05": self.components_for_variance(0.5),
            "k_for_variance_08": self.components_for_variance(0.8),
            "k_for_variance_09": self.components_for_variance(0.9),
            "k_for_variance_095": self.components_for_variance(0.95),
        }


def fit_pca(vectors: np.ndarray, center: bool = True) -> PCAResult:
    """Fit PCA on a matrix of vectors."""
    if vectors.ndim != 2:
        raise ValueError(f"vectors must be 2D, got shape {vectors.shape}")
    if vectors.shape[0] < 2:
        raise ValueError(
            f"need at least 2 vectors to fit PCA, got {vectors.shape[0]}"
        )
    X = np.asarray(vectors, dtype=np.float64)
    n, d = X.shape
    mean = X.mean(axis=0) if center else np.zeros(d, dtype=np.float64)
    Xc = X - mean

    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    components = vt

    if components.shape[0] > 0:
        max_abs_cols = np.argmax(np.abs(components), axis=1)
        signs = np.sign(components[np.arange(components.shape[0]), max_abs_cols])
        signs[signs == 0] = 1.0
        components = components * signs[:, None]

    explained_variance = (s ** 2) / max(n - 1, 1)
    total_var = explained_variance.sum()
    if total_var <= 0:
        raise RuntimeError(
            "Total variance is zero — all input vectors are identical after centering."
        )
    ratio = explained_variance / total_var

    if components.shape[0] < d:
        pad = np.zeros((d - components.shape[0], d), dtype=np.float64)
        components = np.vstack([components, pad])
        explained_variance = np.concatenate(
            [explained_variance, np.zeros(d - explained_variance.shape[0])]
        )
        ratio = np.concatenate([ratio, np.zeros(d - ratio.shape[0])])

    return PCAResult(
        mean=mean.astype(np.float32),
        components=components.astype(np.float32),
        explained_variance=explained_variance.astype(np.float32),
        explained_variance_ratio=ratio.astype(np.float32),
        n_train=int(n),
        d_model=int(d),
    )


def project(result: PCAResult, vectors: np.ndarray, k: int | None = None) -> np.ndarray:
    """Project vectors onto principal components: ``(X - mu) @ V``."""
    if vectors.ndim != 2 or vectors.shape[1] != result.d_model:
        raise ValueError(
            f"expected (n, {result.d_model}), got {vectors.shape}"
        )
    if k is None:
        k = result.n_components
    if not (1 <= k <= result.n_components):
        raise ValueError(
            f"k must be in [1, {result.n_components}], got {k}"
        )
    X = np.asarray(vectors, dtype=np.float32)
    Xc = X - result.mean
    return (Xc @ result.components[:k].T).astype(np.float32)


def reconstruct(
    result: PCAResult,
    projections: np.ndarray,
    k: int | None = None,
) -> np.ndarray:
    """Inverse projection: ``V_k @ z_pca + mu``."""
    if projections.ndim != 2:
        raise ValueError(f"projections must be 2D, got {projections.shape}")
    if k is None:
        k = projections.shape[1]
    if not (1 <= k <= result.n_components):
        raise ValueError(
            f"k must be in [1, {result.n_components}], got {k}"
        )
    if projections.shape[1] < k:
        raise ValueError(
            f"projections has only {projections.shape[1]} components, need {k}"
        )
    Z = projections[:, :k].astype(np.float32)
    V = result.components[:k]
    return (Z @ V + result.mean).astype(np.float32)


def save_pca(result: PCAResult, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "mean.npy", result.mean)
    np.save(out_dir / "components.npy", result.components)
    np.save(out_dir / "explained_variance.npy", result.explained_variance)
    np.save(out_dir / "explained_variance_ratio.npy", result.explained_variance_ratio)
    with open(out_dir / "pca_info.json", "w", encoding="utf-8") as f:
        json.dump(result.as_metadata(), f, indent=2, ensure_ascii=False)


def load_pca(run_dir: str | Path) -> PCAResult:
    run_dir = Path(run_dir)
    mean = np.load(run_dir / "mean.npy")
    components = np.load(run_dir / "components.npy")
    explained_variance = np.load(run_dir / "explained_variance.npy")
    ratio = np.load(run_dir / "explained_variance_ratio.npy")
    n_train = 0
    info_path = run_dir / "pca_info.json"
    if info_path.exists():
        with open(info_path, encoding="utf-8") as f:
            n_train = int(json.load(f).get("n_train", 0))
    return PCAResult(
        mean=mean,
        components=components,
        explained_variance=explained_variance,
        explained_variance_ratio=ratio,
        n_train=n_train,
        d_model=int(mean.shape[0]),
    )
