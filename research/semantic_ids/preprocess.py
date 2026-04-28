"""Linear whitening transform."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

WhiteningMode = Literal["pca", "zca"]


@dataclass
class Whitening:
    """Holds ``mu (d,)``, ``A (d, d)``, ``A_inv (d, d)``, mode, eps."""

    mean: np.ndarray
    A: np.ndarray
    A_inv: np.ndarray
    mode: WhiteningMode = "zca"
    eps: float = 1e-5
    d: int = 0


    @classmethod
    def fit(
        cls,
        vectors: np.ndarray,
        mode: WhiteningMode = "zca",
        eps: float = 1e-5,
    ) -> "Whitening":
        """Learn the whitening transform from rows of ``vectors`` ``(n, d)``."""
        if mode not in ("pca", "zca"):
            raise ValueError(f"unsupported mode={mode!r}")
        x = np.asarray(vectors, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"expected (n, d); got {x.shape}")
        n, d = x.shape
        if n < 2:
            raise ValueError(f"need n >= 2 to fit whitening; got n={n}")

        mean = x.mean(axis=0)
        xc = x - mean
        cov = (xc.T @ xc) / (n - 1)

        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.clip(eigvals, a_min=0.0, a_max=None)

        inv_sqrt = 1.0 / np.sqrt(eigvals + eps)
        sqrt = np.sqrt(eigvals + eps)

        if mode == "pca":
            A = (inv_sqrt[:, None] * eigvecs.T)
            A_inv = (eigvecs * sqrt[None, :])
        else:
            A = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T
            A_inv = eigvecs @ np.diag(sqrt) @ eigvecs.T
            A = 0.5 * (A + A.T)
            A_inv = 0.5 * (A_inv + A_inv.T)

        return cls(
            mean=mean.astype(np.float64),
            A=A.astype(np.float64),
            A_inv=A_inv.astype(np.float64),
            mode=mode,
            eps=float(eps),
            d=int(d),
        )

    def transform(self, z: np.ndarray) -> np.ndarray:
        """``y = (z - mu) @ A.T`` — works with arbitrary leading dims."""
        x = np.asarray(z, dtype=np.float32)
        out = (x - self.mean.astype(np.float32)) @ self.A.T.astype(np.float32)
        return out.astype(np.float32)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        """``z = y @ A_inv.T + μ``."""
        yx = np.asarray(y, dtype=np.float32)
        out = yx @ self.A_inv.T.astype(np.float32) + self.mean.astype(np.float32)
        return out.astype(np.float32)

    def inverse_delta(self, y: np.ndarray) -> np.ndarray:
        """Linear part only, no shift: ``y @ A_inv.T``."""
        yx = np.asarray(y, dtype=np.float32)
        return (yx @ self.A_inv.T.astype(np.float32)).astype(np.float32)


    def save(self, path: str | Path) -> None:
        """Save as ``.npz`` with keys mean, A, A_inv, mode, eps, d."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            mean=self.mean.astype(np.float64),
            A=self.A.astype(np.float64),
            A_inv=self.A_inv.astype(np.float64),
            mode=np.array(self.mode, dtype="<U8"),
            eps=np.float64(self.eps),
            d=np.int64(self.d),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Whitening":
        data = np.load(Path(path), allow_pickle=False)
        mode_raw = data["mode"]
        mode_str = str(mode_raw.item() if hasattr(mode_raw, "item") else mode_raw)
        if mode_str not in ("pca", "zca"):
            raise ValueError(f"invalid mode in file: {mode_str!r}")
        return cls(
            mean=np.array(data["mean"], dtype=np.float64),
            A=np.array(data["A"], dtype=np.float64),
            A_inv=np.array(data["A_inv"], dtype=np.float64),
            mode=mode_str,  # type: ignore[arg-type]
            eps=float(data["eps"]),
            d=int(data["d"]),
        )


    def roundtrip_error(self, z: np.ndarray) -> float:
        """``|inverse(transform(z)) - z|`` (mean L-inf) — for tests."""
        y = self.transform(z)
        z_back = self.inverse(y)
        return float(np.abs(z - z_back).max())
