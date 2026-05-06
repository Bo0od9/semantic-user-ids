"""Flat / PQ / PCA-then-flat quantizers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


@dataclass
class QuantizerFitResult:
    """Diagnostic summary of a fitted flat / PQ / PCA quantizer."""

    kind: str
    n_codebooks: int
    K: int
    D: int
    bit_budget: int
    n_train_points: int
    train_recon_mse: float
    train_inertia: float
    train_mean_cos: float = float("nan")
    extra: dict = field(default_factory=dict)


def _ceil_log2(K: int) -> int:
    return int(np.ceil(np.log2(max(K, 1))))


def _kmeans_fit(
    X: np.ndarray,
    *,
    K: int,
    seed: int,
    n_init: int = 5,
    max_iter: int = 300,
) -> KMeans:
    """Fit ``sklearn.cluster.KMeans`` deterministically."""
    km = KMeans(
        n_clusters=int(K),
        n_init=int(n_init),
        max_iter=int(max_iter),
        random_state=int(seed),
        init="k-means++",
        algorithm="lloyd",
    )
    km.fit(X.astype(np.float64, copy=False))
    return km


def _mean_cos(X: np.ndarray, X_recon: np.ndarray, eps: float = 1e-12) -> float:
    """Mean cosine between pairs of rows in ``X`` and ``X_recon``."""
    num = (X * X_recon).sum(axis=1)
    den = np.linalg.norm(X, axis=1) * np.linalg.norm(X_recon, axis=1)
    den = np.maximum(den, eps)
    return float(np.mean(num / den))




@dataclass
class FlatKMeansQuantizer:
    """Single-level k-means quantizer with K centroids in the input space."""

    K: int
    seed: int
    n_init: int = 5
    max_iter: int = 300
    centroids: np.ndarray | None = field(default=None, init=False)
    fit_summary: QuantizerFitResult | None = field(default=None, init=False)

    def fit(self, X: np.ndarray) -> "FlatKMeansQuantizer":
        arr = np.ascontiguousarray(X.astype(np.float64, copy=False))
        assert arr.ndim == 2, f"expected 2-D input, got {arr.shape}"
        km = _kmeans_fit(
            arr, K=self.K, seed=self.seed, n_init=self.n_init, max_iter=self.max_iter
        )
        self.centroids = km.cluster_centers_.astype(np.float64, copy=False)
        labels = km.labels_.astype(np.int64, copy=False)
        recon = self.centroids[labels]
        mse = float(np.mean((arr - recon) ** 2))
        cos = _mean_cos(arr, recon)
        self.fit_summary = QuantizerFitResult(
            kind="flat_kmeans",
            n_codebooks=1,
            K=int(self.K),
            D=1,
            bit_budget=_ceil_log2(self.K),
            n_train_points=int(arr.shape[0]),
            train_recon_mse=mse,
            train_inertia=float(km.inertia_),
            train_mean_cos=cos,
        )
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        assert self.centroids is not None, "call fit() first"
        arr = np.ascontiguousarray(X.astype(np.float64, copy=False))
        dots = arr @ self.centroids.T
        c_norm_sq = np.einsum("ij,ij->i", self.centroids, self.centroids)
        labels = np.argmin(c_norm_sq[None, :] - 2.0 * dots, axis=1)
        return labels.astype(np.int64).reshape(-1, 1)




@dataclass
class PQQuantizer:
    """Product Quantization with M sub-vectors × K centroids per sub-vector."""

    M: int
    K: int
    seed: int
    n_init: int = 5
    max_iter: int = 300
    sub_widths: tuple[int, ...] | None = field(default=None, init=False)
    codebooks: list[np.ndarray] | None = field(default=None, init=False)
    fit_summary: QuantizerFitResult | None = field(default=None, init=False)

    @staticmethod
    def _split_widths(d: int, M: int) -> tuple[int, ...]:
        base = d // M
        widths = [base] * M
        widths[-1] = d - base * (M - 1)
        return tuple(widths)

    def fit(self, X: np.ndarray) -> "PQQuantizer":
        arr = np.ascontiguousarray(X.astype(np.float64, copy=False))
        assert arr.ndim == 2, f"expected 2-D input, got {arr.shape}"
        n, d = arr.shape
        widths = self._split_widths(d, self.M)
        self.sub_widths = widths
        codebooks = []
        offsets = [0]
        for w in widths:
            offsets.append(offsets[-1] + w)
        recon_chunks = []
        for m in range(self.M):
            sub = arr[:, offsets[m] : offsets[m + 1]]
            km = _kmeans_fit(
                sub,
                K=self.K,
                seed=self.seed * 1000 + m,
                n_init=self.n_init,
                max_iter=self.max_iter,
            )
            codebooks.append(km.cluster_centers_.astype(np.float64, copy=False))
            recon_chunks.append(km.cluster_centers_[km.labels_])
        self.codebooks = codebooks
        recon = np.concatenate(recon_chunks, axis=1)
        mse = float(np.mean((arr - recon) ** 2))
        cos = _mean_cos(arr, recon)
        bits = self.M * _ceil_log2(self.K)
        self.fit_summary = QuantizerFitResult(
            kind="pq",
            n_codebooks=int(self.M),
            K=int(self.K),
            D=int(self.M),
            bit_budget=int(bits),
            n_train_points=int(n),
            train_recon_mse=mse,
            train_inertia=float("nan"),
            train_mean_cos=cos,
            extra={"sub_widths": list(widths)},
        )
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        assert self.codebooks is not None and self.sub_widths is not None, (
            "call fit() first"
        )
        arr = np.ascontiguousarray(X.astype(np.float64, copy=False))
        n = arr.shape[0]
        codes = np.empty((n, self.M), dtype=np.int64)
        offset = 0
        for m, w in enumerate(self.sub_widths):
            sub = arr[:, offset : offset + w]
            book = self.codebooks[m]
            dots = sub @ book.T
            c_norm_sq = np.einsum("ij,ij->i", book, book)
            codes[:, m] = np.argmin(c_norm_sq[None, :] - 2.0 * dots, axis=1)
            offset += w
        return codes




@dataclass
class PCAKMeansQuantizer:
    """PCA(d → pca_dim) followed by flat k-means with K centroids."""

    pca_dim: int
    K: int
    seed: int
    n_init: int = 5
    max_iter: int = 300
    pca: PCA | None = field(default=None, init=False)
    centroids: np.ndarray | None = field(default=None, init=False)
    fit_summary: QuantizerFitResult | None = field(default=None, init=False)

    def fit(self, X: np.ndarray) -> "PCAKMeansQuantizer":
        arr = np.ascontiguousarray(X.astype(np.float64, copy=False))
        assert arr.ndim == 2, f"expected 2-D input, got {arr.shape}"
        self.pca = PCA(
            n_components=int(self.pca_dim),
            svd_solver="full",
            random_state=int(self.seed),
        )
        z = self.pca.fit_transform(arr)
        km = _kmeans_fit(
            z, K=self.K, seed=self.seed, n_init=self.n_init, max_iter=self.max_iter
        )
        self.centroids = km.cluster_centers_.astype(np.float64, copy=False)
        labels = km.labels_.astype(np.int64, copy=False)
        recon_z = self.centroids[labels]
        recon = self.pca.inverse_transform(recon_z)
        mse = float(np.mean((arr - recon) ** 2))
        cos = _mean_cos(arr, recon)
        self.fit_summary = QuantizerFitResult(
            kind="pca_kmeans",
            n_codebooks=1,
            K=int(self.K),
            D=1,
            bit_budget=_ceil_log2(self.K),
            n_train_points=int(arr.shape[0]),
            train_recon_mse=mse,
            train_inertia=float(km.inertia_),
            train_mean_cos=cos,
            extra={
                "pca_dim": int(self.pca_dim),
                "explained_variance_ratio_sum": float(
                    self.pca.explained_variance_ratio_.sum()
                ),
            },
        )
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        assert self.pca is not None and self.centroids is not None, "call fit() first"
        arr = np.ascontiguousarray(X.astype(np.float64, copy=False))
        z = self.pca.transform(arr)
        dots = z @ self.centroids.T
        c_norm_sq = np.einsum("ij,ij->i", self.centroids, self.centroids)
        labels = np.argmin(c_norm_sq[None, :] - 2.0 * dots, axis=1)
        return labels.astype(np.int64).reshape(-1, 1)




def save_user_codes_layout(
    out_dir: Path | str,
    *,
    train_codes: np.ndarray,
    val_codes: np.ndarray,
    test_codes: np.ndarray,
    train_user_ids: np.ndarray,
    val_user_ids: np.ndarray,
    test_user_ids: np.ndarray,
    metadata: dict,
) -> Path:
    """Persist quantizer codes in the layout used by RQ-VAE / HSK-Means."""
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "train_codes.npy", train_codes.astype(np.int64, copy=False))
    np.save(path / "val_codes.npy", val_codes.astype(np.int64, copy=False))
    np.save(path / "test_codes.npy", test_codes.astype(np.int64, copy=False))
    np.save(
        path / "train_user_ids.npy", train_user_ids.astype(np.int64, copy=False)
    )
    np.save(path / "val_user_ids.npy", val_user_ids.astype(np.int64, copy=False))
    np.save(path / "test_user_ids.npy", test_user_ids.astype(np.int64, copy=False))
    with (path / "extraction.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False, sort_keys=True)
    return path


__all__ = [
    "FlatKMeansQuantizer",
    "PCAKMeansQuantizer",
    "PQQuantizer",
    "QuantizerFitResult",
    "save_user_codes_layout",
]
