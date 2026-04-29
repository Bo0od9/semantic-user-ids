"""User-vector loader for the TIGER-style RQ-VAE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import USER_VECTORS_DIR


@dataclass
class UserSplit:
    vecs: np.ndarray
    user_ids: np.ndarray


def _load_split(source_dir: Path, split: str) -> UserSplit | None:
    vp = source_dir / f"{split}_vecs.npy"
    up = source_dir / f"{split}_user_ids.npy"
    if not vp.exists():
        return None
    if not up.exists():
        raise FileNotFoundError(
            f"vectors {vp} present but user_ids {up} missing — inconsistent layout"
        )
    vecs = np.load(vp).astype(np.float32, copy=False)
    user_ids = np.load(up).astype(np.int64, copy=False)
    return UserSplit(vecs=vecs, user_ids=user_ids)


def load_user_splits(source_run: str) -> dict[str, UserSplit]:
    """Load all available splits (train, val, test) for source_run."""
    src_dir = USER_VECTORS_DIR / source_run
    assert src_dir.exists(), f"source vectors not found: {src_dir}"
    out: dict[str, UserSplit] = {}
    for split in ("train", "val", "test"):
        sp = _load_split(src_dir, split)
        if sp is not None:
            out[split] = sp
    assert "train" in out, f"train split is required, missing in {src_dir}"
    return out


def load_concatenated_users(source_run: str, splits: tuple[str, ...] = ("train", "val", "test")) -> UserSplit:
    """All users (train + val + test) in one array."""
    by_split = load_user_splits(source_run)
    parts = [by_split[s] for s in splits if s in by_split]
    vecs = np.concatenate([p.vecs for p in parts], axis=0)
    uids = np.concatenate([p.user_ids for p in parts], axis=0)
    return UserSplit(vecs=vecs, user_ids=uids)




class UserVectorDataset(Dataset[torch.Tensor]):
    """Minimal wrapper over a numpy array of user vectors."""

    def __init__(self, vecs: np.ndarray, user_ids: np.ndarray | None = None) -> None:
        assert vecs.ndim == 2, f"vecs: ожидался 2D, получено {vecs.shape}"
        self._x = torch.from_numpy(vecs.astype(np.float32, copy=False))
        self._ids = (
            torch.from_numpy(user_ids.astype(np.int64, copy=False))
            if user_ids is not None
            else None
        )

    def __len__(self) -> int:
        return self._x.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self._x[idx]
