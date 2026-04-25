"""Per-user vector dataset for RQ-VAE input."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class UserVectorDataset(torch.utils.data.Dataset):
    """Flat per-user vector dataset."""

    def __init__(
        self,
        vectors: np.ndarray,
        user_ids: np.ndarray | None = None,
    ) -> None:
        assert vectors.ndim == 2, f"vectors must be (n_users, d), got {vectors.shape}"
        if user_ids is None:
            user_ids = np.arange(vectors.shape[0], dtype=np.int64)
        else:
            assert user_ids.shape == (vectors.shape[0],), (
                f"user_ids shape {user_ids.shape} inconsistent with "
                f"vectors shape {vectors.shape}"
            )
        self.vectors = vectors.astype(np.float32, copy=False)
        self.user_ids = user_ids.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return self.vectors.shape[0]

    def __getitem__(self, idx: int) -> dict:
        return {
            "vec": self.vectors[idx],
            "uid": int(self.user_ids[idx]),
        }


def load_user_vectors(
    vecs_path: str | Path,
    ids_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(vectors, user_ids)`` from numpy files."""
    vecs = np.load(vecs_path)
    if ids_path is not None:
        ids = np.load(ids_path)
    else:
        ids = np.arange(vecs.shape[0], dtype=np.int64)
    return vecs.astype(np.float32, copy=False), ids.astype(np.int64, copy=False)
