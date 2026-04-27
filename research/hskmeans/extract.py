"""Code extraction for hierarchical spherical k-means runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import HSKMeansQuantizer


@torch.no_grad()
def extract_codes(
    model: HSKMeansQuantizer,
    vectors: np.ndarray,
    batch_size: int,
    device: torch.device | str,
) -> np.ndarray:
    """Encode ``vectors`` in batches and return int64 codes ``(N, D)``."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    was_training = model.training
    model.eval()
    try:
        chunks: list[np.ndarray] = []
        for start in range(0, vectors.shape[0], batch_size):
            end = min(start + batch_size, vectors.shape[0])
            z = torch.from_numpy(vectors[start:end].astype(np.float32, copy=False)).to(dev)
            chunks.append(model.encode(z).cpu().numpy().astype(np.int64))
        return np.concatenate(chunks, axis=0)
    finally:
        model.train(was_training)


def extract_and_save_codes(
    model: HSKMeansQuantizer,
    vectors_dir: Path,
    out_dir: Path,
    batch_size: int,
    device: torch.device | str,
) -> None:
    """Save ``{split}_codes.npy`` and ``{split}_user_ids.npy`` for all splits."""
    vectors_dir = Path(vectors_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        vec_path = vectors_dir / f"{split}_vecs.npy"
        uid_path = vectors_dir / f"{split}_user_ids.npy"
        if not vec_path.exists():
            continue
        if not uid_path.exists():
            raise FileNotFoundError(
                f"found {vec_path} but {uid_path} missing — inconsistent source layout"
            )
        vecs = np.load(vec_path).astype(np.float32, copy=False)
        uids = np.load(uid_path).astype(np.int64, copy=False)
        codes = extract_codes(model, vecs, batch_size=batch_size, device=device)
        np.save(out_dir / f"{split}_codes.npy", codes)
        np.save(out_dir / f"{split}_user_ids.npy", uids)
