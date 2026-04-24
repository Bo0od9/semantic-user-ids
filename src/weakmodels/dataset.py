"""Dataset / collate for weak models. Extends the fusion dataset with a"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch


def build_user_id_map(
    sequences_splits: Iterable[dict[int, np.ndarray]],
) -> dict[int, int]:
    """Assign dense ids ``[0, n_users)`` to the union of all uids across splits."""
    union: set[int] = set()
    for seqs in sequences_splits:
        union.update(int(uid) for uid in seqs)
    return {uid: idx for idx, uid in enumerate(sorted(union))}


class WeakTrainDataset(torch.utils.data.Dataset):
    """Next-item training samples: (prev history items, next items, user_idx, codes)."""

    def __init__(
        self,
        sequences: dict[int, np.ndarray],
        user_codes: dict[int, np.ndarray],
        user_id_map: dict[int, int],
        max_seq_len: int,
        min_len: int = 2,
    ) -> None:
        self.sequences = sequences
        self.user_codes = user_codes
        self.user_id_map = user_id_map
        self.max_seq_len = max_seq_len
        self.user_ids = sorted(
            uid
            for uid, s in sequences.items()
            if s.shape[0] >= min_len and uid in user_codes and uid in user_id_map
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
            "user_idx": self.user_id_map[uid],
            "items": items,
            "positives": positives,
            "codes": self.user_codes[uid],
        }


class WeakEvalDataset(torch.utils.data.Dataset):
    """One sample per eligible eval user with dense prefix + user_idx + codes."""

    def __init__(
        self,
        prefix_sequences: dict[int, np.ndarray],
        user_codes: dict[int, np.ndarray],
        user_id_map: dict[int, int],
        max_seq_len: int,
        user_ids_filter: Iterable[int] | None = None,
    ) -> None:
        self.prefix_sequences = prefix_sequences
        self.user_codes = user_codes
        self.user_id_map = user_id_map
        self.max_seq_len = max_seq_len
        keys = set(prefix_sequences.keys()) & set(user_codes.keys()) & set(user_id_map.keys())
        if user_ids_filter is not None:
            keys &= set(int(u) for u in user_ids_filter)
        self.user_ids = sorted(u for u in keys if prefix_sequences[u].shape[0] >= 1)

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray | int]:
        uid = self.user_ids[idx]
        prefix = self.prefix_sequences[uid][-self.max_seq_len :]
        return {
            "uid": uid,
            "user_idx": self.user_id_map[uid],
            "items": prefix,
            "codes": self.user_codes[uid],
        }


def _pack_codes(batch: Sequence[dict]) -> torch.Tensor:
    codes_np = np.stack([s["codes"] for s in batch], axis=0)
    t = torch.from_numpy(codes_np)
    if t.dtype in (torch.int32, torch.int64):
        return t.long()
    return t.float()


def collate_weak_train(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    items_flat = np.concatenate([s["items"] for s in batch])
    positives_flat = np.concatenate([s["positives"] for s in batch])
    lengths = np.fromiter(
        (len(s["items"]) for s in batch), dtype=np.int64, count=len(batch)
    )
    uids = np.fromiter((s["uid"] for s in batch), dtype=np.int64, count=len(batch))
    user_idx = np.fromiter(
        (s["user_idx"] for s in batch), dtype=np.int64, count=len(batch)
    )
    return {
        "items": torch.from_numpy(items_flat).long(),
        "positives": torch.from_numpy(positives_flat).long(),
        "lengths": torch.from_numpy(lengths).long(),
        "uids": torch.from_numpy(uids).long(),
        "user_idx": torch.from_numpy(user_idx).long(),
        "codes": _pack_codes(batch),
    }


def collate_weak_eval(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    items_flat = np.concatenate([s["items"] for s in batch])
    lengths = np.fromiter(
        (len(s["items"]) for s in batch), dtype=np.int64, count=len(batch)
    )
    uids = np.fromiter((s["uid"] for s in batch), dtype=np.int64, count=len(batch))
    user_idx = np.fromiter(
        (s["user_idx"] for s in batch), dtype=np.int64, count=len(batch)
    )
    return {
        "items": torch.from_numpy(items_flat).long(),
        "lengths": torch.from_numpy(lengths).long(),
        "uids": torch.from_numpy(uids).long(),
        "user_idx": torch.from_numpy(user_idx).long(),
        "codes": _pack_codes(batch),
    }
