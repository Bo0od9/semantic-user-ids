"""Extract RK-Means codes for the train/val/test splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import RKMeansQuantizer


@torch.no_grad()
def extract_codes(
    model: RKMeansQuantizer,
    vectors: np.ndarray,
    batch_size: int,
    device: torch.device | str,
) -> np.ndarray:
    """Run ``vectors`` through the model in batches and return ``(N, D)`` int64 codes."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    was_training = model.training
    model.eval()
    try:
        n = vectors.shape[0]
        chunks: list[np.ndarray] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            z = torch.from_numpy(vectors[start:end].astype(np.float32, copy=False)).to(dev)
            codes = model.encode(z)
            chunks.append(codes.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.int64)
    finally:
        model.train(was_training)


def extract_and_save_codes(
    model: RKMeansQuantizer,
    vectors_dir: Path,
    out_dir: Path,
    batch_size: int,
    device: torch.device | str,
) -> None:
    """Read vecs/user_ids from ``vectors_dir`` and save codes to ``out_dir``."""
    vectors_dir = Path(vectors_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        vp = vectors_dir / f"{split}_vecs.npy"
        up = vectors_dir / f"{split}_user_ids.npy"
        if not vp.exists():
            continue
        if not up.exists():
            raise FileNotFoundError(
                f"found {vp} but {up} missing — inconsistent source layout"
            )
        vecs = np.load(vp).astype(np.float32, copy=False)
        uids = np.load(up).astype(np.int64, copy=False)
        codes = extract_codes(model, vecs, batch_size, device)
        np.save(out_dir / f"{split}_codes.npy", codes)
        np.save(out_dir / f"{split}_user_ids.npy", uids)
