from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.retrieval.hybrid_candidates import gen_hybrid_allocation_pad


N_ITEMS = 50
GLOBAL_POP = np.arange(20, 40, dtype=np.int64)


def _seen_csr(rows_seen: dict[int, list[int]], n_q: int, n_items: int = N_ITEMS) -> csr_matrix:
    """Helper: build a (n_q, n_items) CSR encoding per-row seen items."""
    data, ind, indptr = [], [], [0]
    for r in range(n_q):
        seen = rows_seen.get(r, [])
        for it in seen:
            data.append(1)
            ind.append(int(it))
        indptr.append(len(data))
    return csr_matrix((data, ind, indptr), shape=(n_q, n_items))


def test_allocation_basic_no_dedup() -> None:
    """Disjoint sources: pure concat up to K1+K2, then global pop pad."""
    A = np.array([[1, 2, 3, 4, 5]], dtype=np.int64)
    B = np.array([[6, 7, 8, 9, 10]], dtype=np.int64)
    out = gen_hybrid_allocation_pad(
        A, B, K1=3, K2=2, M=5,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
    )
    assert out.shape == (1, 5)
    assert out.dtype == np.int64
    np.testing.assert_array_equal(out[0], [1, 2, 3, 6, 7])


def test_allocation_with_dedup_priority() -> None:
    """A-priority dedup: B item that also appears in A is dropped from B slot."""
    A = np.array([[1, 2, 3]], dtype=np.int64)
    B = np.array([[2, 4, 5]], dtype=np.int64)
    out = gen_hybrid_allocation_pad(
        A, B, K1=3, K2=3, M=5,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
    )
    np.testing.assert_array_equal(out[0], [1, 2, 3, 4, 5])


def test_pad_fills_to_M_with_global_pop() -> None:
    """Pool smaller than M: global_pop fills the remainder."""
    A = np.array([[1, 2]], dtype=np.int64)
    B = np.array([[3, 4]], dtype=np.int64)
    out = gen_hybrid_allocation_pad(
        A, B, K1=2, K2=2, M=8,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
    )
    np.testing.assert_array_equal(out[0], [1, 2, 3, 4, 20, 21, 22, 23])


def test_exclude_seen_double_mask_across_levels() -> None:
    """exclude_seen=True must drop forbidden items from A, B, AND global pad."""
    A = np.array([[1, 2, 3]], dtype=np.int64)
    B = np.array([[4, 5, 20]], dtype=np.int64)
    seen_csr = _seen_csr({0: [2, 20, 21]}, n_q=1)
    out = gen_hybrid_allocation_pad(
        A, B, K1=3, K2=3, M=6,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=True, user_seen_csr=seen_csr, n_items=N_ITEMS,
    )
    out_set = set(int(x) for x in out[0])
    assert 2 not in out_set
    assert 20 not in out_set
    assert 21 not in out_set
    assert 1 in out_set
    assert 3 in out_set
    assert 4 in out_set
    assert 5 in out_set
    assert len(out_set) == 6


def test_K1_exceeds_source_budget_raises() -> None:
    A = np.array([[1, 2, 3]], dtype=np.int64)
    B = np.array([[4, 5, 6]], dtype=np.int64)
    with pytest.raises(AssertionError, match="K1=4 exceeds"):
        gen_hybrid_allocation_pad(
            A, B, K1=4, K2=1, M=5,
            global_pop_fallback=GLOBAL_POP,
            exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
        )


def test_identical_sources_dedup_to_K1_unique() -> None:
    """If A == B, dedup leaves only K1 unique items, then pad."""
    A = np.arange(1, 11, dtype=np.int64).reshape(1, -1)
    B = A.copy()
    out = gen_hybrid_allocation_pad(
        A, B, K1=5, K2=5, M=15,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
    )
    np.testing.assert_array_equal(out[0][:5], [1, 2, 3, 4, 5])
    assert set(int(x) for x in out[0][5:]) <= set(GLOBAL_POP.tolist())
    assert len(set(int(x) for x in out[0])) == 15


def test_zero_K1_pure_source_b() -> None:
    """K1=0 collapses to pure source B (then pad)."""
    A = np.array([[1, 2, 3]], dtype=np.int64)
    B = np.array([[4, 5, 6]], dtype=np.int64)
    out = gen_hybrid_allocation_pad(
        A, B, K1=0, K2=3, M=5,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
    )
    np.testing.assert_array_equal(out[0], [4, 5, 6, 20, 21])


def test_zero_K2_pure_source_a() -> None:
    """K2=0 collapses to pure source A (then pad)."""
    A = np.array([[1, 2, 3]], dtype=np.int64)
    B = np.array([[4, 5, 6]], dtype=np.int64)
    out = gen_hybrid_allocation_pad(
        A, B, K1=3, K2=0, M=5,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
    )
    np.testing.assert_array_equal(out[0], [1, 2, 3, 20, 21])


def test_K1_K2_both_zero_raises() -> None:
    A = np.array([[1, 2]], dtype=np.int64)
    B = np.array([[3, 4]], dtype=np.int64)
    with pytest.raises(AssertionError, match="K1 \\+ K2 must be positive"):
        gen_hybrid_allocation_pad(
            A, B, K1=0, K2=0, M=2,
            global_pop_fallback=GLOBAL_POP,
            exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
        )


def test_shape_and_dtype_multirow() -> None:
    """Multi-row output preserves shape and int64 dtype."""
    n_q = 7
    A = np.tile(np.arange(1, 11, dtype=np.int64), (n_q, 1))
    B = np.tile(np.arange(11, 21, dtype=np.int64), (n_q, 1))
    out = gen_hybrid_allocation_pad(
        A, B, K1=8, K2=2, M=10,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
    )
    assert out.shape == (n_q, 10)
    assert out.dtype == np.int64
    for i in range(n_q):
        assert len(set(int(x) for x in out[i])) == 10


def test_exclude_seen_requires_csr() -> None:
    A = np.array([[1, 2, 3]], dtype=np.int64)
    B = np.array([[4, 5, 6]], dtype=np.int64)
    with pytest.raises(AssertionError, match="exclude_seen=True requires user_seen_csr"):
        gen_hybrid_allocation_pad(
            A, B, K1=2, K2=2, M=5,
            global_pop_fallback=GLOBAL_POP,
            exclude_seen=True, user_seen_csr=None, n_items=N_ITEMS,
        )


def test_source_shape_mismatch_raises() -> None:
    A = np.zeros((3, 10), dtype=np.int64)
    B = np.zeros((3, 12), dtype=np.int64)
    with pytest.raises(AssertionError, match="source shape mismatch"):
        gen_hybrid_allocation_pad(
            A, B, K1=5, K2=5, M=10,
            global_pop_fallback=GLOBAL_POP,
            exclude_seen=False, user_seen_csr=None, n_items=N_ITEMS,
        )


def test_idempotent_double_mask_when_sources_already_excluded() -> None:
    """Sources already exclude_seen masked → re-applying forbidden is a no-op."""
    A = np.array([[1, 3, 4]], dtype=np.int64)
    B = np.array([[5, 6, 7]], dtype=np.int64)
    seen_csr = _seen_csr({0: [2]}, n_q=1)
    out = gen_hybrid_allocation_pad(
        A, B, K1=3, K2=2, M=5,
        global_pop_fallback=GLOBAL_POP,
        exclude_seen=True, user_seen_csr=seen_csr, n_items=N_ITEMS,
    )
    np.testing.assert_array_equal(out[0], [1, 3, 4, 5, 6])
