"""Hybrid candidate generation — allocation-then-pad merge of two sources."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from src.retrieval.candidates_lib import pad_to_M_excluding, union_with_priority


def _seen_set_for_row(csr: csr_matrix, row: int) -> set[int]:
    """Cheap per-row seen-items set (mirror of ``run_efficiency_frontier._seen_set_for_row``)."""
    s = int(csr.indptr[row])
    e = int(csr.indptr[row + 1])
    if s == e:
        return set()
    return set(int(x) for x in csr.indices[s:e].tolist())


def gen_hybrid_allocation_pad(
    source_a: np.ndarray,
    source_b: np.ndarray,
    K1: int,
    K2: int,
    M: int,
    global_pop_fallback: np.ndarray,
    *,
    exclude_seen: bool,
    user_seen_csr: csr_matrix | None,
    n_items: int,
) -> np.ndarray:
    """Allocation-then-pad hybrid merge of two candidate sources."""
    assert source_a.ndim == 2 and source_b.ndim == 2, "sources must be 2D"
    assert source_a.shape == source_b.shape, (
        f"source shape mismatch: {source_a.shape} vs {source_b.shape}"
    )
    assert K1 >= 0 and K2 >= 0, f"K1, K2 must be non-negative, got K1={K1}, K2={K2}"
    assert K1 + K2 > 0, "K1 + K2 must be positive"
    M_src = int(source_a.shape[1])
    assert K1 <= M_src, f"K1={K1} exceeds source budget M_src={M_src}"
    assert K2 <= M_src, f"K2={K2} exceeds source budget M_src={M_src}"
    assert M >= 1, f"M must be >= 1, got {M}"
    if exclude_seen:
        assert user_seen_csr is not None, "exclude_seen=True requires user_seen_csr"

    n_q = int(source_a.shape[0])
    pool_budget = K1 + K2
    out = np.zeros((n_q, M), dtype=np.int64)
    fb = global_pop_fallback.astype(np.int64)

    for i in range(n_q):
        primary_a = source_a[i, :K1] if K1 > 0 else np.empty(0, dtype=np.int64)
        primary_b = source_b[i, :K2] if K2 > 0 else np.empty(0, dtype=np.int64)
        primary = np.concatenate(
            [primary_a.astype(np.int64), primary_b.astype(np.int64)]
        )
        deduped = union_with_priority(
            primary, fallback_top=np.empty(0, dtype=np.int64), M=pool_budget
        )

        forbidden: set[int] = set()
        if exclude_seen:
            forbidden = _seen_set_for_row(user_seen_csr, i)

        out[i] = pad_to_M_excluding(
            deduped, fb, M=M, n_items=n_items, forbidden=forbidden,
        )

    return out


__all__ = ["gen_hybrid_allocation_pad"]
