"""Batch collation for fusion train/eval datasets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def collate_fusion_train(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    items_flat = np.concatenate([s["items"] for s in batch])
    positives_flat = np.concatenate([s["positives"] for s in batch])
    lengths = np.fromiter(
        (len(s["items"]) for s in batch), dtype=np.int64, count=len(batch)
    )
    uids = np.fromiter((s["uid"] for s in batch), dtype=np.int64, count=len(batch))
    codes_np = np.stack([s["codes"] for s in batch], axis=0)

    codes_t = torch.from_numpy(codes_np)
    if codes_t.dtype in (torch.int32, torch.int64):
        codes_t = codes_t.long()
    elif codes_t.dtype in (torch.float32, torch.float64):
        codes_t = codes_t.float()

    return {
        "items": torch.from_numpy(items_flat).long(),
        "positives": torch.from_numpy(positives_flat).long(),
        "lengths": torch.from_numpy(lengths).long(),
        "uids": torch.from_numpy(uids).long(),
        "codes": codes_t,
    }


def collate_fusion_eval(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    items_flat = np.concatenate([s["items"] for s in batch])
    lengths = np.fromiter(
        (len(s["items"]) for s in batch), dtype=np.int64, count=len(batch)
    )
    uids = np.fromiter((s["uid"] for s in batch), dtype=np.int64, count=len(batch))
    codes_np = np.stack([s["codes"] for s in batch], axis=0)

    codes_t = torch.from_numpy(codes_np)
    if codes_t.dtype in (torch.int32, torch.int64):
        codes_t = codes_t.long()
    elif codes_t.dtype in (torch.float32, torch.float64):
        codes_t = codes_t.float()

    return {
        "items": torch.from_numpy(items_flat).long(),
        "lengths": torch.from_numpy(lengths).long(),
        "uids": torch.from_numpy(uids).long(),
        "codes": codes_t,
    }
