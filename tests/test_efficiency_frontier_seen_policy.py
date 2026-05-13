from __future__ import annotations

import inspect

import numpy as np
import scipy.sparse as sp

from scripts.run_efficiency_frontier import (
    gen_continuous_knn,
    gen_global_pop,
    gen_prefix,
)


def _csr_with_seen(n_users: int, n_items: int, seen: dict[int, list[int]]) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    for u, items in seen.items():
        for it in items:
            rows.append(u)
            cols.append(it)
    if not rows:
        return sp.csr_matrix((n_users, n_items), dtype=np.int64)
    data = np.ones(len(rows), dtype=np.int64)
    return sp.csr_matrix(
        (data, (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(n_users, n_items),
    )


def test_gen_global_pop_excludes_seen():
    n_items = 10
    fb = np.array([5, 3, 1, 7, 2], dtype=np.int64)
    seen = _csr_with_seen(n_users=2, n_items=n_items, seen={0: [5], 1: []})
    cands = gen_global_pop(
        n_q=2, M=3, fallback_top=fb,
        exclude_seen=True, user_seen_csr=seen, n_items=n_items,
    )
    assert cands.shape == (2, 3)
    assert 5 not in cands[0].tolist()
    assert cands[1].tolist() == [5, 3, 1]


def test_gen_global_pop_keep_seen_returns_seen():
    fb = np.array([5, 3, 1, 7, 2], dtype=np.int64)
    cands = gen_global_pop(n_q=2, M=3, fallback_top=fb)
    assert cands[0].tolist() == [5, 3, 1]
    assert cands[1].tolist() == [5, 3, 1]


def test_gen_prefix_excludes_seen():
    n_items = 10
    n_train = 3
    train_uids_sorted = np.array([10, 20, 30], dtype=np.int64)
    train_uid_to_idx = {int(u): i for i, u in enumerate(train_uids_sorted)}
    M_distinct = sp.csr_matrix(
        (
            np.array([1, 1, 1, 1], dtype=np.int64),
            (np.array([0, 1, 2, 0]), np.array([5, 5, 5, 3])),
        ),
        shape=(n_train, n_items),
    )
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]] = [
        {},
        {(0,): np.array([0, 1, 2], dtype=np.int64)},
    ]
    split_codes = np.array([[0], [0]], dtype=np.int64)
    query_uids = np.array([100, 200], dtype=np.int64)
    fb = np.array([5, 3, 1], dtype=np.int64)
    seen = _csr_with_seen(n_users=2, n_items=n_items, seen={0: [5], 1: []})

    cands = gen_prefix(
        split_codes, prefix_groups, M_distinct,
        depth=1, M=3, fallback_top=fb,
        query_uids=query_uids, train_uid_to_idx=train_uid_to_idx,
        exclude_seen=True, user_seen_csr=seen,
    )
    assert cands.shape == (2, 3)
    assert 5 not in cands[0].tolist()
    assert 5 in cands[1].tolist()


def test_gen_continuous_knn_excludes_seen():
    n_items = 10
    z_train = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    z_query = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    train_uids_sorted = np.array([10, 20, 30], dtype=np.int64)
    query_uids = np.array([100, 200], dtype=np.int64)
    M_distinct = sp.csr_matrix(
        (
            np.array([1, 1, 1], dtype=np.int64),
            (np.array([0, 1, 2]), np.array([5, 7, 5])),
        ),
        shape=(3, n_items),
    )
    fb = np.array([5, 3, 1], dtype=np.int64)
    seen = _csr_with_seen(n_users=2, n_items=n_items, seen={0: [5], 1: []})

    cands = gen_continuous_knn(
        z_query, z_train, train_uids_sorted, query_uids,
        n_neighbors=1, M_distinct=M_distinct, M=3, fallback_top=fb,
        exclude_seen=True, user_seen_csr=seen,
    )
    assert cands.shape == (2, 3)
    assert 5 not in cands[0].tolist()


def test_seen_policy_keep_vs_exclude_differ():
    """On a setup where the only hot item is also seen, the two policies must diverge."""
    n_items = 10
    fb = np.array([5, 3, 1], dtype=np.int64)
    seen = _csr_with_seen(n_users=1, n_items=n_items, seen={0: [5]})
    keep = gen_global_pop(n_q=1, M=3, fallback_top=fb)
    excl = gen_global_pop(
        n_q=1, M=3, fallback_top=fb,
        exclude_seen=True, user_seen_csr=seen, n_items=n_items,
    )
    assert keep[0, 0] == 5
    assert excl[0, 0] != 5
    assert set(excl[0].tolist()).isdisjoint({5})


def test_default_seen_policy_is_keep_seen():
    """Defaults guarantee back-compat with the 3 existing efficiency_frontier seed runs."""
    sigs = {
        gen_global_pop.__name__: inspect.signature(gen_global_pop),
        gen_prefix.__name__: inspect.signature(gen_prefix),
        gen_continuous_knn.__name__: inspect.signature(gen_continuous_knn),
    }
    for name, sig in sigs.items():
        assert "exclude_seen" in sig.parameters, f"{name}: missing exclude_seen"
        assert sig.parameters["exclude_seen"].default is False, (
            f"{name}: exclude_seen default must be False (legacy behaviour)"
        )
        assert "user_seen_csr" in sig.parameters, f"{name}: missing user_seen_csr"
        assert sig.parameters["user_seen_csr"].default is None, (
            f"{name}: user_seen_csr default must be None"
        )
