"""Collate functions for the CodeOnlyMF model."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def collate_codemf_train(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    positives_flat = np.concatenate([s["positives"] for s in batch])
    lengths = np.fromiter(
        (len(s["positives"]) for s in batch), dtype=np.int64, count=len(batch)
    )
    uids = np.fromiter((s["uid"] for s in batch), dtype=np.int64, count=len(batch))
    codes = np.stack([s["codes"] for s in batch], axis=0).astype(np.int64)

    return {
        "positives": torch.from_numpy(positives_flat).long(),
        "lengths": torch.from_numpy(lengths).long(),
        "uids": torch.from_numpy(uids).long(),
        "codes": torch.from_numpy(codes).long(),
    }


def collate_codemf_eval(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    uids = np.fromiter((s["uid"] for s in batch), dtype=np.int64, count=len(batch))
    codes = np.stack([s["codes"] for s in batch], axis=0).astype(np.int64)
    return {
        "uids": torch.from_numpy(uids).long(),
        "codes": torch.from_numpy(codes).long(),
    }
