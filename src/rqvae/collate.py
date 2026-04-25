from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def collate_vectors(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    """Stack a list of ``{"vec": (d,), "uid": int}`` samples into a batch dict."""
    vecs = np.stack([b["vec"] for b in batch], axis=0)
    uids = np.fromiter((b["uid"] for b in batch), dtype=np.int64, count=len(batch))
    return {
        "vecs": torch.from_numpy(vecs).float(),
        "uids": torch.from_numpy(uids).long(),
    }
