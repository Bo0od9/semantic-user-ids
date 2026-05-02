"""Extract fused user vectors for eval / downstream steps."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader

from .collate import collate_fusion_eval
from .dataset import FusionEvalDataset
from .model import FusionModel


@torch.no_grad()
def infer_fused_user_vectors(
    model: FusionModel,
    dataset: FusionEvalDataset,
    batch_size: int,
    device: torch.device | str,
    pooling: Literal["last", "mean"] = "last",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(user_ids, z_u_fused)`` for every eval user."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    use_cuda = dev.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fusion_eval,
        shuffle=False,
        pin_memory=use_cuda,
    )
    model.eval()

    uid_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []

    for batch in loader:
        items = batch["items"].to(dev, non_blocking=use_cuda)
        lengths = batch["lengths"].to(dev, non_blocking=use_cuda)
        codes = batch["codes"].to(dev, non_blocking=use_cuda)

        fused, mask = model(items, lengths, codes)
        if pooling == "last":
            last_idx = (lengths - 1).clamp(min=0)
            batch_idx = torch.arange(fused.shape[0], device=fused.device)
            z_u = fused[batch_idx, last_idx]
        elif pooling == "mean":
            m = mask.unsqueeze(-1).to(fused.dtype)
            summed = (fused * m).sum(dim=1)
            denom = lengths.clamp(min=1).to(fused.dtype).unsqueeze(-1)
            z_u = summed / denom
        else:
            raise ValueError(f"Unknown pooling {pooling!r}; expected 'last' or 'mean'")

        empty = lengths == 0
        if empty.any():
            z_u[empty] = 0.0

        uid_chunks.append(batch["uids"].numpy())
        z_chunks.append(z_u.detach().cpu().numpy())

    uids = np.concatenate(uid_chunks).astype(np.int64)
    vecs = np.concatenate(z_chunks, axis=0).astype(np.float32)
    assert np.all(uids[:-1] < uids[1:]), "user_ids from FusionEvalDataset must be sorted ASC"
    return uids, vecs
