"""Leave-one-user-out (LOO) helpers for prefix-based retrieval."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.sparse import csr_matrix

from .group_retrieval import top_k_with_tiebreak


def group_count_vector(group_idx: np.ndarray, M: csr_matrix) -> np.ndarray:
    """Sum of CSR rows for ``group_idx``. Returns float64 of length ``n_items``."""
    n_items = M.shape[1]
    if group_idx.size == 0:
        return np.zeros(n_items, dtype=np.float64)
    return np.asarray(M[group_idx].sum(axis=0)).flatten().astype(np.float64)


def is_self_in_group(self_idx: int | None, sorted_group: np.ndarray) -> bool:
    """O(log n) membership check via sorted-group bisect."""
    if self_idx is None or sorted_group.size == 0:
        return False
    pos = int(np.searchsorted(sorted_group, int(self_idx)))
    if pos == sorted_group.size:
        return False
    return bool(sorted_group[pos] == int(self_idx))


_is_self_in_group = is_self_in_group


def loo_count_vector(
    group_counts: np.ndarray,
    sorted_group_idx: np.ndarray,
    self_idx: int | None,
    M: csr_matrix,
) -> np.ndarray:
    """Subtract the self-row from cached group counts iff self ∈ group."""
    if self_idx is None:
        return group_counts
    if not _is_self_in_group(int(self_idx), sorted_group_idx):
        return group_counts
    self_row = np.asarray(M[int(self_idx)].todense()).flatten().astype(np.float64)
    out = group_counts - self_row
    np.maximum(out, 0.0, out=out)
    return out


def loo_distinct_vector(
    group_distinct_counts: np.ndarray,
    sorted_group_idx: np.ndarray,
    self_idx: int | None,
    M_distinct: csr_matrix,
) -> np.ndarray:
    """LOO for binarised (distinct-user) counts."""
    if self_idx is None:
        return group_distinct_counts
    if not _is_self_in_group(int(self_idx), sorted_group_idx):
        return group_distinct_counts
    self_row = np.asarray(M_distinct[int(self_idx)].todense()).flatten().astype(np.float64)
    out = group_distinct_counts - self_row
    np.maximum(out, 0.0, out=out)
    return out


def loo_top_k(
    group_counts: np.ndarray,
    sorted_group_idx: np.ndarray,
    self_idx: int | None,
    M: csr_matrix,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """LOO subtract + top-K with canonical tie-break."""
    counts_no_self = loo_count_vector(group_counts, sorted_group_idx, self_idx, M)
    return top_k_with_tiebreak(counts_no_self, k)


class PrefixLOORanker:
    """Per-prefix LOO driver with cached count vectors."""

    def __init__(
        self,
        prefix_groups: Sequence[dict[tuple[int, ...], np.ndarray]],
        M: csr_matrix,
        M_distinct: csr_matrix | None,
        train_uid_to_idx: dict[int, int],
    ) -> None:
        self.prefix_groups = prefix_groups
        self.M = M
        self.M_distinct = M_distinct
        self.train_uid_to_idx = train_uid_to_idx
        self._cache: dict[
            tuple[int, tuple[int, ...]],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
        ] = {}

    def _prefix_data(
        self,
        depth: int,
        prefix: tuple[int, ...],
        want_distinct: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        ck = (depth, prefix)
        cached = self._cache.get(ck)
        if cached is not None and (cached[3] is not None or not want_distinct):
            return cached
        if cached is not None:
            group_idx, sorted_idx, counts, _ = cached
        else:
            group_idx = self.prefix_groups[depth].get(prefix, np.empty(0, dtype=np.int64))
            sorted_idx = np.sort(group_idx) if group_idx.size > 0 else group_idx
            counts = group_count_vector(group_idx, self.M)
        distinct = None
        if want_distinct and self.M_distinct is not None:
            distinct = group_count_vector(group_idx, self.M_distinct)
        cached = (group_idx, sorted_idx, counts, distinct)
        self._cache[ck] = cached
        return cached

    def rank(
        self,
        uids: np.ndarray,
        split_codes: np.ndarray,
        depth: int,
        k: int,
        fallback: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Top-K per query with LOO over count CSR ``M``."""
        n_q = uids.shape[0]
        items = np.zeros((n_q, k), dtype=np.int64)
        scores = np.zeros((n_q, k), dtype=np.float32)
        sizes = np.zeros(n_q, dtype=np.int64)
        fb_items, fb_scores = fallback
        for i in range(n_q):
            prefix = tuple(int(x) for x in split_codes[i, :depth])
            group_idx, sorted_idx, counts, _ = self._prefix_data(depth, prefix, want_distinct=False)
            self_idx = self.train_uid_to_idx.get(int(uids[i]))
            in_group = self_idx is not None and _is_self_in_group(int(self_idx), sorted_idx)
            eff_size = int(group_idx.size - (1 if in_group else 0))
            sizes[i] = eff_size
            if eff_size <= 0:
                items[i] = fb_items
                scores[i] = fb_scores
                continue
            it, sc = loo_top_k(counts, sorted_idx, self_idx, self.M, k)
            items[i] = it
            scores[i] = sc
        return items, scores, sizes

    def score_vector_distinct(
        self,
        uid: int,
        code: np.ndarray,
        depth: int,
    ) -> tuple[np.ndarray, int]:
        """LOO-corrected distinct-popularity vector for ensemble scoring."""
        assert self.M_distinct is not None, "score_vector_distinct requires M_distinct"
        prefix = tuple(int(x) for x in code[:depth])
        group_idx, sorted_idx, _, distinct = self._prefix_data(depth, prefix, want_distinct=True)
        assert distinct is not None
        self_idx = self.train_uid_to_idx.get(int(uid))
        in_group = self_idx is not None and _is_self_in_group(int(self_idx), sorted_idx)
        eff = int(group_idx.size - (1 if in_group else 0))
        loo = loo_distinct_vector(distinct, sorted_idx, self_idx, self.M_distinct)
        return loo, eff

    def group_size(
        self,
        uid: int,
        code: np.ndarray,
        depth: int,
    ) -> int:
        """LOO group size for a query at the given depth."""
        prefix = tuple(int(x) for x in code[:depth])
        group_idx, sorted_idx, _, _ = self._prefix_data(depth, prefix, want_distinct=False)
        self_idx = self.train_uid_to_idx.get(int(uid))
        in_group = self_idx is not None and _is_self_in_group(int(self_idx), sorted_idx)
        return int(group_idx.size - (1 if in_group else 0))


def loo_group_indices(
    group_idx: np.ndarray,
    self_idx: int | None,
) -> np.ndarray:
    r"""Return ``group_idx \ {self_idx}``. Mirrors the §2.3-2.5 convention."""
    if self_idx is None or group_idx.size == 0:
        return group_idx
    return group_idx[group_idx != self_idx]


__all__ = [
    "PrefixLOORanker",
    "group_count_vector",
    "is_self_in_group",
    "loo_count_vector",
    "loo_distinct_vector",
    "loo_group_indices",
    "loo_top_k",
]
