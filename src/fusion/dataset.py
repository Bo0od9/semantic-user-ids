"""Fusion datasets: per-user (sequence, code) pairs for training and eval."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

UserCodes = dict[int, np.ndarray]


class FusionTrainDataset(torch.utils.data.Dataset):
    """Next-item training samples enriched with a per-user code."""

    def __init__(
        self,
        sequences: dict[int, np.ndarray],
        user_codes: UserCodes,
        max_seq_len: int,
        min_len: int = 2,
    ) -> None:
        self.sequences = sequences
        self.user_codes = user_codes
        self.max_seq_len = max_seq_len
        self.user_ids = sorted(
            uid
            for uid, s in sequences.items()
            if s.shape[0] >= min_len and uid in user_codes
        )

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray | int]:
        uid = self.user_ids[idx]
        seq = self.sequences[uid]
        items = seq[:-1][-self.max_seq_len :]
        positives = seq[1:][-self.max_seq_len :]
        return {
            "uid": uid,
            "items": items,
            "positives": positives,
            "codes": self.user_codes[uid],
        }


class FusionEvalDataset(torch.utils.data.Dataset):
    """One sample per eligible eval user: dense prefix + per-user code."""

    def __init__(
        self,
        prefix_sequences: dict[int, np.ndarray],
        user_codes: UserCodes,
        max_seq_len: int,
        user_ids_filter: Iterable[int] | None = None,
    ) -> None:
        self.prefix_sequences = prefix_sequences
        self.user_codes = user_codes
        self.max_seq_len = max_seq_len
        keys = set(prefix_sequences.keys()) & set(user_codes.keys())
        if user_ids_filter is not None:
            keys &= set(int(u) for u in user_ids_filter)
        self.user_ids = sorted(u for u in keys if prefix_sequences[u].shape[0] >= 1)

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray | int]:
        uid = self.user_ids[idx]
        prefix = self.prefix_sequences[uid][-self.max_seq_len :]
        return {"uid": uid, "items": prefix, "codes": self.user_codes[uid]}
