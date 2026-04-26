"""Retrieval primitives for group- and prefix-based scoring."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.sparse import csr_matrix


def build_user_item_matrix(
    sequences: dict[int, np.ndarray],
    user_ids_sorted: np.ndarray,
    n_items: int,
) -> csr_matrix:
    """Sparse ``(n_users, n_items)`` listen-count matrix on train."""
    rows: list[int] = []
    cols: list[int] = []
    data: list[int] = []
    for i, uid in enumerate(user_ids_sorted):
        items = sequences[int(uid)]
        if items.size == 0:
            continue
        unique, counts = np.unique(items, return_counts=True)
        rows.extend([i] * unique.shape[0])
        cols.extend(unique.tolist())
        data.extend(counts.tolist())
    return csr_matrix(
        (np.asarray(data, dtype=np.int64),
         (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(len(user_ids_sorted), n_items),
    )


def top_k_with_tiebreak(counts: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-K item ids by count, tied items sorted by id ASC."""
    n = counts.shape[0]
    nz_idx = np.nonzero(counts)[0]
    nz_counts = counts[nz_idx]
    nz_order = np.lexsort((nz_idx, -nz_counts))
    nz_sorted = nz_idx[nz_order]
    if nz_sorted.shape[0] >= k:
        out_idx = nz_sorted[:k]
        return out_idx, counts[out_idx].astype(np.float32)
    missing = k - nz_sorted.shape[0]
    nz_set = set(nz_idx.tolist())
    pad: list[int] = []
    for i in range(n):
        if i in nz_set:
            continue
        pad.append(i)
        if len(pad) == missing:
            break
    out_idx = np.concatenate([nz_sorted, np.asarray(pad, dtype=np.int64)])
    return out_idx, counts[out_idx].astype(np.float32)


def top_k_in_group(
    group_train_indices: np.ndarray,
    user_item_matrix: csr_matrix,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum CSR rows of the group, return top-K items with tie-break."""
    if group_train_indices.size == 0:
        zeros = np.zeros(user_item_matrix.shape[1], dtype=np.int64)
        return top_k_with_tiebreak(zeros, k)
    counts = np.asarray(user_item_matrix[group_train_indices].sum(axis=0)).flatten()
    return top_k_with_tiebreak(counts, k)


def build_code_groups(
    train_codes: np.ndarray,
    train_user_ids: np.ndarray,
) -> dict[tuple[int, ...], np.ndarray]:
    """Map ``(c_1, …, c_D) → indices into train_user_ids``."""
    assert train_codes.shape[0] == train_user_ids.shape[0]
    groups: dict[tuple[int, ...], list[int]] = {}
    for i in range(train_codes.shape[0]):
        key = tuple(int(x) for x in train_codes[i])
        groups.setdefault(key, []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in groups.items()}


def build_prefix_groups(
    train_codes: np.ndarray,
    train_user_ids: np.ndarray,
) -> list[dict[tuple[int, ...], np.ndarray]]:
    """Build prefix-keyed groups for prefix lengths k = 1, …, D."""
    assert train_codes.shape[0] == train_user_ids.shape[0]
    D = train_codes.shape[1]
    out: list[dict[tuple[int, ...], np.ndarray]] = [{}]
    for k in range(1, D + 1):
        groups: dict[tuple[int, ...], list[int]] = {}
        for i in range(train_codes.shape[0]):
            key = tuple(int(x) for x in train_codes[i, :k])
            groups.setdefault(key, []).append(i)
        out.append({key: np.asarray(v, dtype=np.int64) for key, v in groups.items()})
    return out


def longest_prefix_match(
    query_codes: np.ndarray,
    query_user_ids: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    train_uid_to_idx: dict[int, int],
    min_group_size: int = 1,
) -> tuple[list[np.ndarray], np.ndarray]:
    """For each query, find the longest-prefix train group of size ≥ ``min_group_size``."""
    n_query, D = query_codes.shape
    assert len(prefix_groups) == D + 1, (
        f"prefix_groups should have length D+1={D + 1}, got {len(prefix_groups)}"
    )
    groups: list[np.ndarray] = []
    levels = np.zeros(n_query, dtype=np.int8)
    for i in range(n_query):
        q_uid = int(query_user_ids[i])
        self_idx = train_uid_to_idx.get(q_uid)
        match = np.empty(0, dtype=np.int64)
        match_lvl = 0
        for k in range(D, 0, -1):
            prefix = tuple(int(x) for x in query_codes[i, :k])
            g = prefix_groups[k].get(prefix, None)
            if g is None:
                continue
            if self_idx is not None:
                g = g[g != self_idx]
            if g.size >= min_group_size:
                match = g
                match_lvl = k
                break
        groups.append(match)
        levels[i] = match_lvl
    return groups, levels


def knn_neighbors(
    query_vecs: np.ndarray,
    train_vecs: np.ndarray,
    k: int,
    query_user_ids: np.ndarray,
    train_user_ids: np.ndarray,
    exclude_self: bool = True,
) -> np.ndarray:
    """Per-query top-k train indices by cosine similarity."""
    q = query_vecs / (np.linalg.norm(query_vecs, axis=1, keepdims=True) + 1e-12)
    t = train_vecs / (np.linalg.norm(train_vecs, axis=1, keepdims=True) + 1e-12)
    sims = q @ t.T
    if exclude_self:
        train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_user_ids)}
        for q_row, q_uid in enumerate(query_user_ids):
            t_idx = train_uid_to_idx.get(int(q_uid))
            if t_idx is not None:
                sims[q_row, t_idx] = -np.inf
    n_train = sims.shape[1]
    if k >= n_train:
        order = np.argsort(-sims, axis=1)[:, :n_train]
    else:
        part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(part.shape[0])[:, None]
        part_sims = sims[rows, part]
        sort_idx = np.argsort(-part_sims, axis=1, kind='stable')
        order = part[rows, sort_idx]
    return order.astype(np.int64)


def weighted_multi_level_score(
    query_codes: np.ndarray,
    query_user_ids: np.ndarray,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]],
    user_item_matrix: csr_matrix,
    train_uid_to_idx: dict[int, int],
    weights: np.ndarray,
    k: int,
    fallback_top_k: tuple[np.ndarray, np.ndarray],
    normalize_by_group_size: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Multi-level prefix scoring with per-level weights."""
    n_query, D = query_codes.shape
    n_items = user_item_matrix.shape[1]
    assert weights.shape == (D,), f"weights shape {weights.shape} must be ({D},)"
    out_items = np.zeros((n_query, k), dtype=np.int64)
    out_scores = np.zeros((n_query, k), dtype=np.float32)
    n_levels_used = np.zeros(n_query, dtype=np.int8)
    fb_items, fb_scores = fallback_top_k
    n_fallback = 0
    weights_f = weights.astype(np.float64)

    for i in range(n_query):
        q_uid = int(query_user_ids[i])
        self_idx = train_uid_to_idx.get(q_uid)
        scores = np.zeros(n_items, dtype=np.float64)
        levels_hit = 0
        for level in range(1, D + 1):
            prefix = tuple(int(x) for x in query_codes[i, :level])
            g = prefix_groups[level].get(prefix, None)
            if g is None or g.size == 0:
                continue
            if self_idx is not None:
                g = g[g != self_idx]
            if g.size == 0:
                continue
            counts = np.asarray(user_item_matrix[g].sum(axis=0)).flatten().astype(np.float64)
            denom = float(g.size) if normalize_by_group_size else 1.0
            scores += weights_f[level - 1] * counts / denom
            levels_hit += 1

        if levels_hit == 0:
            out_items[i] = fb_items
            out_scores[i] = fb_scores
            n_fallback += 1
        else:
            top_idx, top_sc = top_k_with_tiebreak(scores, k)
            out_items[i] = top_idx
            out_scores[i] = top_sc.astype(np.float32)
        n_levels_used[i] = levels_hit
    return out_items, out_scores, n_fallback, n_levels_used


def rank_by_groups(
    query_user_ids: np.ndarray,
    groups: Iterable[np.ndarray],
    user_item_matrix: csr_matrix,
    k: int,
    fallback_top_k: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generic driver: rank top-K items per query using its group."""
    n_query = query_user_ids.shape[0]
    out_items = np.zeros((n_query, k), dtype=np.int64)
    out_scores = np.zeros((n_query, k), dtype=np.float32)
    fb_items, fb_scores = fallback_top_k
    n_fallback = 0
    for i, g in enumerate(groups):
        if g is None or g.size == 0:
            out_items[i] = fb_items
            out_scores[i] = fb_scores
            n_fallback += 1
            continue
        items, scores = top_k_in_group(g, user_item_matrix, k)
        out_items[i] = items
        out_scores[i] = scores
    return out_items, out_scores, n_fallback
