"""Shared candidate-generation primitives for the retrieval pipelines."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix


def binarize_csr(M: csr_matrix) -> csr_matrix:
    """Return a copy of ``M`` with non-zero entries set to 1 (distinct mask)."""
    out = M.copy()
    out.data = (out.data > 0).astype(np.int64)
    out.eliminate_zeros()
    return out


def items_sorted_from_counts(counts: np.ndarray) -> np.ndarray:
    """All items with non-zero count, sorted by count DESC + id ASC."""
    nz_idx = np.nonzero(counts)[0]
    if nz_idx.size == 0:
        return np.empty(0, dtype=np.int64)
    nz_counts = counts[nz_idx]
    order = np.lexsort((nz_idx, -nz_counts))
    return nz_idx[order].astype(np.int64)


def pad_to_M(
    primary: np.ndarray,
    fallback_top: np.ndarray,
    M: int,
    n_items: int,
) -> np.ndarray:
    """Concatenate ``primary`` + ``fallback_top`` (skipping dups) up to exactly M."""
    if primary.size >= M:
        return primary[:M].astype(np.int64)
    needed = M - primary.size
    seen = set(int(x) for x in primary.tolist())
    pad: list[int] = []
    for it in fallback_top.tolist():
        if int(it) in seen:
            continue
        pad.append(int(it))
        if len(pad) == needed:
            break
    if len(pad) < needed:
        seen2 = seen | set(pad)
        for i in range(n_items):
            if i in seen2:
                continue
            pad.append(int(i))
            if len(pad) == needed:
                break
    return np.concatenate([primary.astype(np.int64), np.asarray(pad, dtype=np.int64)])


def pad_to_M_excluding(
    primary: np.ndarray,
    fallback_top: np.ndarray,
    M: int,
    n_items: int,
    forbidden: set[int] | None = None,
) -> np.ndarray:
    """Pad ``primary`` with ``fallback_top`` and ``range(n_items)`` up to M, skipping ``forbidden``."""
    forbidden = forbidden or set()
    seen: set[int] = set()
    out: list[int] = []
    for it in primary.tolist():
        it_i = int(it)
        if it_i in forbidden or it_i in seen:
            continue
        seen.add(it_i)
        out.append(it_i)
        if len(out) >= M:
            return np.asarray(out, dtype=np.int64)
    for it in fallback_top.tolist():
        it_i = int(it)
        if it_i in forbidden or it_i in seen:
            continue
        seen.add(it_i)
        out.append(it_i)
        if len(out) >= M:
            return np.asarray(out, dtype=np.int64)
    for it in range(n_items):
        if it in forbidden or it in seen:
            continue
        seen.add(it)
        out.append(it)
        if len(out) >= M:
            return np.asarray(out, dtype=np.int64)
    if len(out) < M:
        raise ValueError(
            f"Could not produce {M} candidates after excluding "
            f"{len(forbidden)} forbidden items (got {len(out)} unique)"
        )
    return np.asarray(out, dtype=np.int64)


def topM_global(
    fallback_top: np.ndarray,
    M: int,
) -> np.ndarray:
    """Top-M items by global distinct popularity (with id-asc fallback)."""
    if fallback_top.size >= M:
        return fallback_top[:M].astype(np.int64)
    seen = set(fallback_top.tolist())
    pad: list[int] = []
    n_items = int(fallback_top.size)
    for i in range(n_items):
        if i in seen:
            continue
        pad.append(i)
        if len(pad) >= M - fallback_top.size:
            break
    return np.concatenate([fallback_top.astype(np.int64), np.asarray(pad, dtype=np.int64)])


def union_with_priority(
    primary_items: np.ndarray,
    fallback_top: np.ndarray,
    M: int,
) -> np.ndarray:
    """Union: ``primary_items`` first (in their order), then ``fallback_top`` without dups, up to M."""
    seen: set[int] = set()
    out: list[int] = []
    for arr in (primary_items, fallback_top):
        for it in arr.tolist():
            if it in seen:
                continue
            seen.add(int(it))
            out.append(int(it))
            if len(out) >= M:
                break
        if len(out) >= M:
            break
    return np.asarray(out[:M], dtype=np.int64)


def group_items_sorted(
    group_train_indices: np.ndarray,
    M_distinct: csr_matrix,
) -> np.ndarray:
    """All items with non-zero distinct-count in group, sorted by count DESC + id ASC."""
    if group_train_indices.size == 0:
        return np.empty(0, dtype=np.int64)
    counts = np.asarray(M_distinct[group_train_indices].sum(axis=0)).flatten()
    return items_sorted_from_counts(counts)


def build_uid_stable_permutation(
    user_ids_by_split: dict[str, np.ndarray],
    seed: int,
) -> dict[int, int]:
    """uid → donor_uid permutation that preserves split-membership pattern."""
    split_sets = {sp: set(int(u) for u in uids) for sp, uids in user_ids_by_split.items()}
    all_uids = sorted(set().union(*split_sets.values()))
    groups: dict[tuple[bool, bool, bool], list[int]] = defaultdict(list)
    for uid in all_uids:
        key = tuple(uid in split_sets[sp] for sp in ("train", "val", "test"))
        groups[key].append(uid)
    rng = np.random.default_rng(seed)
    donor_by_uid: dict[int, int] = {}
    for uids_in_group in groups.values():
        arr = np.asarray(sorted(uids_in_group), dtype=np.int64)
        donors = arr[rng.permutation(arr.shape[0])]
        for uid, donor in zip(arr.tolist(), donors.tolist(), strict=True):
            donor_by_uid[int(uid)] = int(donor)
    return donor_by_uid


__all__ = [
    "binarize_csr",
    "build_uid_stable_permutation",
    "group_items_sorted",
    "items_sorted_from_counts",
    "pad_to_M",
    "pad_to_M_excluding",
    "topM_global",
    "union_with_priority",
]
