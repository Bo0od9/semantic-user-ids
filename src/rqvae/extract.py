"""Extract RQ-VAE codes from ``z_u^content`` and save to disk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import RQVAE


@torch.no_grad()
def extract_codes(
    model: RQVAE,
    vectors: np.ndarray,
    batch_size: int,
    device: torch.device | str,
) -> np.ndarray:
    """Return ``(n_users, D)`` int64 code matrix for ``vectors``."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    was_training = model.training
    model.eval()
    try:
        n = vectors.shape[0]
        chunks: list[np.ndarray] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            z = torch.from_numpy(vectors[start:end]).to(dev)
            codes = model.encode(z)
            chunks.append(codes.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.int64)
    finally:
        model.train(was_training)


def extract_and_save_codes(
    model: RQVAE,
    vectors_dir: Path,
    out_dir: Path,
    batch_size: int,
    device: torch.device | str,
) -> None:
    """Load train/val/test ``z_u^content`` from ``vectors_dir``, save codes to ``out_dir``."""
    vectors_dir = Path(vectors_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        vecs_path = vectors_dir / f"{split}_vecs.npy"
        ids_path = vectors_dir / f"{split}_user_ids.npy"
        if not vecs_path.exists():
            continue
        if not ids_path.exists():
            raise FileNotFoundError(
                f"found {vecs_path} but corresponding {ids_path} is missing — "
                f"the vectors_dir layout is inconsistent"
            )
        vecs = np.load(vecs_path).astype(np.float32, copy=False)
        ids = np.load(ids_path).astype(np.int64, copy=False)
        codes = extract_codes(model, vecs, batch_size, device)
        np.save(out_dir / f"{split}_codes.npy", codes)
        np.save(out_dir / f"{split}_user_ids.npy", ids)
