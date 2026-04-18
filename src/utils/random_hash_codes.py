"""Uid-stable random-hash code helpers for score-ensemble controls."""

from __future__ import annotations

import numpy as np


def _build_random_hash_codes(
    uids: np.ndarray,
    branching: tuple[int, ...],
    seed: int,
) -> np.ndarray:
    """Per-uid uniform-random integer codes, stable wrt uid order."""
    rng = np.random.default_rng(int(seed) + 1979 * sum(branching))
    order = np.argsort(uids)
    n = order.shape[0]
    codes = np.empty((n, len(branching)), dtype=np.int64)
    for d, K_d in enumerate(branching):
        codes[:, d] = rng.integers(0, K_d, size=n)
    inv = np.empty_like(order)
    inv[order] = np.arange(n)
    return codes[inv]


def _build_uid_stable_random_hash_split_codes(
    train_uids: np.ndarray,
    split_uids: dict[str, np.ndarray],
    branching: tuple[int, ...],
    seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Uid-stable random_hash_user mapping shared by train/val/test."""
    all_uids = np.unique(
        np.concatenate(
            [train_uids.astype(np.int64)]
            + [arr.astype(np.int64) for arr in split_uids.values()]
        )
    )
    all_codes = _build_random_hash_codes(all_uids, branching, seed=seed)
    code_by_uid: dict[int, np.ndarray] = {
        int(uid): all_codes[i] for i, uid in enumerate(all_uids)
    }

    def _gather(uids: np.ndarray) -> np.ndarray:
        out = np.empty((uids.shape[0], len(branching)), dtype=np.int64)
        for i, uid in enumerate(uids):
            key = int(uid)
            if key not in code_by_uid:
                raise KeyError(
                    f"random_hash_user: uid={key} missing from global mapping"
                )
            out[i] = code_by_uid[key]
        return out

    train_codes = _gather(train_uids)
    split_codes = {sp: _gather(uids) for sp, uids in split_uids.items()}
    return train_codes, split_codes


__all__ = [
    "_build_random_hash_codes",
    "_build_uid_stable_random_hash_split_codes",
]
