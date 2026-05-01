"""MI-PROTO-RQ quantizer: global audio prototypes + residual KMeans on interest vectors."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np


EPS = 1e-12


@dataclass(frozen=True)
class MIProtoConfig:
    """Hyper-parameters of MI-PROTO-RQ."""

    G: int = 128
    K_int: int = 3
    D: int = 3
    K: int = 64
    min_items_per_interest: int = 1
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def l2_normalize(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


class MIProtoQuantizer:
    """MI-PROTO-RQ with numpy storage."""

    def __init__(self, cfg: MIProtoConfig) -> None:
        self.cfg = cfg
        self.prototype_centroids: np.ndarray | None = None
        self.rq_codebooks: list[np.ndarray] = []
        self.d: int | None = None


    def fit_prototypes(self, item_emb: np.ndarray) -> None:
        from sklearn.cluster import MiniBatchKMeans

        self.d = int(item_emb.shape[1])
        km = MiniBatchKMeans(
            n_clusters=int(self.cfg.G),
            random_state=int(self.cfg.seed),
            batch_size=8192,
            n_init=5,
            max_iter=100,
            reassignment_ratio=0.01,
        )
        km.fit(item_emb.astype(np.float32, copy=False))
        self.prototype_centroids = km.cluster_centers_.astype(np.float32)

    def assign_prototypes(self, item_emb: np.ndarray) -> np.ndarray:
        assert self.prototype_centroids is not None, "prototypes not fitted"
        out = np.empty(len(item_emb), dtype=np.int32)
        c = self.prototype_centroids
        cc = (c * c).sum(axis=1)
        chunk = 200_000
        for start in range(0, len(item_emb), chunk):
            end = min(start + chunk, len(item_emb))
            x = item_emb[start:end]
            xx = (x * x).sum(axis=1, keepdims=True)
            d = xx - 2.0 * x @ c.T + cc
            out[start:end] = d.argmin(axis=1).astype(np.int32)
        return out


    def fit_rq(self, vectors: np.ndarray) -> np.ndarray:
        """Fit residual KMeans on interest vectors. Returns (N, D) codes."""
        from sklearn.cluster import KMeans

        assert vectors.ndim == 2, f"expected 2D, got {vectors.shape}"
        residual = vectors.astype(np.float32).copy()
        residual = l2_normalize(residual)
        n, d = residual.shape
        self.d = d
        codes = np.zeros((n, int(self.cfg.D)), dtype=np.int32)
        self.rq_codebooks = []
        for m in range(int(self.cfg.D)):
            k_eff = min(int(self.cfg.K), n)
            km = KMeans(
                n_clusters=k_eff,
                n_init=10,
                random_state=int(self.cfg.seed) + m + 1,
            )
            c = km.fit_predict(residual).astype(np.int32)
            centers = km.cluster_centers_.astype(np.float32)
            if k_eff < self.cfg.K:
                pad = np.zeros((self.cfg.K - k_eff, d), dtype=np.float32)
                centers = np.vstack([centers, pad])
            self.rq_codebooks.append(centers)
            codes[:, m] = c
            residual = residual - centers[c]
        return codes

    def encode_interest_vectors(self, vectors: np.ndarray) -> np.ndarray:
        assert self.rq_codebooks, "rq not fitted"
        residual = l2_normalize(vectors.astype(np.float32, copy=False))
        codes = np.zeros((len(vectors), int(self.cfg.D)), dtype=np.int32)
        for m, centers in enumerate(self.rq_codebooks):
            xx = (residual * residual).sum(axis=1, keepdims=True)
            cc = (centers * centers).sum(axis=1)
            d = xx - 2.0 * residual @ centers.T + cc
            c = d.argmin(axis=1).astype(np.int32)
            codes[:, m] = c
            residual = residual - centers[c]
        return codes

    def reconstruct_interest_vectors(self, codes: np.ndarray) -> np.ndarray:
        assert self.rq_codebooks
        z_hat = np.zeros((len(codes), self.rq_codebooks[0].shape[1]), dtype=np.float32)
        for m, centers in enumerate(self.rq_codebooks):
            z_hat += centers[codes[:, m]]
        return z_hat


    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "cfg_G": self.cfg.G,
            "cfg_K_int": self.cfg.K_int,
            "cfg_D": self.cfg.D,
            "cfg_K": self.cfg.K,
            "cfg_min_items_per_interest": self.cfg.min_items_per_interest,
            "cfg_seed": self.cfg.seed,
            "prototype_centroids": self.prototype_centroids,
        }
        for m, cb in enumerate(self.rq_codebooks):
            payload[f"rq_codebook_{m}"] = cb
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "MIProtoQuantizer":
        z = np.load(path, allow_pickle=False)
        cfg = MIProtoConfig(
            G=int(z["cfg_G"]),
            K_int=int(z["cfg_K_int"]),
            D=int(z["cfg_D"]),
            K=int(z["cfg_K"]),
            min_items_per_interest=int(z["cfg_min_items_per_interest"]),
            seed=int(z["cfg_seed"]),
        )
        m = cls(cfg)
        m.prototype_centroids = z["prototype_centroids"].astype(np.float32)
        m.rq_codebooks = [
            z[f"rq_codebook_{i}"].astype(np.float32) for i in range(cfg.D)
        ]
        m.d = int(m.prototype_centroids.shape[1])
        return m
