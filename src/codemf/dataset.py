"""Datasets for the CodeOnlyMF model."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

UserCodes = dict[int, np.ndarray]


class CodeMFTrainDataset(torch.utils.data.Dataset):
    """``(user code, positives)`` pairs for sampled softmax."""

    def __init__(
        self,
        sequences: dict[int, np.ndarray],
        user_codes: UserCodes,
        max_seq_len: int,
        min_len: int = 2,
    ) -> None:
        self.sequences = sequences
        self.user_codes = user_codes
        self.max_seq_len = int(max_seq_len)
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
        positives = seq[1:][-self.max_seq_len :]
        return {
            "uid": uid,
            "positives": positives,
            "codes": self.user_codes[uid],
        }


class CodeMFEvalDataset(torch.utils.data.Dataset):
    """One sample per eval user: only its code."""

    def __init__(
        self,
        user_codes: UserCodes,
        user_ids_filter: Iterable[int] | None = None,
    ) -> None:
        self.user_codes = user_codes
        keys = set(user_codes.keys())
        if user_ids_filter is not None:
            keys &= set(int(u) for u in user_ids_filter)
        self.user_ids = sorted(keys)

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray | int]:
        uid = self.user_ids[idx]
        return {"uid": uid, "codes": self.user_codes[uid]}
