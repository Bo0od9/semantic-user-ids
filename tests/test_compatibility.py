from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.semantic_stats.compatibility import (
    apply_loo_full,
    apply_loo_to_user_row,
    build_compatibility_table,
    expand_compat_to_items,
)


def _make_synthetic(
    *,
    n_users: int = 6,
    n_items: int = 6,
) -> tuple[np.ndarray, np.ndarray, csr_matrix]:
    """3 user groups × 3 item groups + a deliberately skewed M."""
    user_codes = np.array(
        [[0, 0], [0, 0], [1, 1], [1, 1], [2, 2], [2, 2]], dtype=np.int64
    )
    item_codes = np.array(
        [[0, 0], [0, 0], [1, 1], [1, 1], [2, 2], [2, 2]], dtype=np.int64
    )
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for u in range(n_users):
        u_g = int(user_codes[u, 0])
        for j in range(n_items):
            j_g = int(item_codes[j, 0])
            count = 5 if u_g == j_g else 1
            rows.append(u)
            cols.append(j)
            data.append(count)
    M = csr_matrix(
        (np.asarray(data, dtype=np.float64),
         (np.asarray(rows, dtype=np.int64),
          np.asarray(cols, dtype=np.int64))),
        shape=(n_users, n_items),
    )
    return user_codes, item_codes, M


def test_aggregation_matches_hand_computed_counts() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=0.0)
    expected_count = np.array(
        [[20, 4, 4], [4, 20, 4], [4, 4, 20]], dtype=np.float64
    )
    np.testing.assert_array_equal(t.count_gh, expected_count)
    expected_count_g = expected_count.sum(axis=1)
    expected_count_h = expected_count.sum(axis=0)
    np.testing.assert_array_equal(t.count_g, expected_count_g)
    np.testing.assert_array_equal(t.count_h, expected_count_h)
    assert t.n_total == float(expected_count.sum())


def test_alpha_zero_gives_raw_log_lift() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=0.0)
    diag = float(t.compat[0, 0])
    expected = float(np.log((20 / 28) / (28 / 84)))
    assert abs(diag - expected) < 1e-5, f"{diag} vs {expected}"


def test_alpha_large_pulls_compat_to_zero() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t_small = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=1e-3)
    t_huge = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=1e6)
    assert np.abs(t_huge.compat).max() < np.abs(t_small.compat).max() / 100.0


def test_expand_compat_to_items_broadcasts_correctly() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=0.0)
    user_idx = 0
    listens_per_group = np.zeros(t.item_group_keys.shape[0], dtype=np.float64)
    row = apply_loo_to_user_row(t, user_idx, listens_per_group)
    per_item = expand_compat_to_items(row, t.item_group_idx)
    assert per_item.shape == (M.shape[1],)
    g0_items = np.where(t.item_group_idx == 0)[0]
    assert np.allclose(per_item[g0_items], per_item[g0_items[0]])


def test_loo_subtracts_user_from_count_g_and_count_gh() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=0.0)
    user_idx = 0
    listens_per_group = np.array([10.0, 2.0, 2.0])
    loo_row = apply_loo_to_user_row(t, user_idx, listens_per_group)
    expected_h0 = float(np.log((10 / 14) / (28 / 84)))
    assert abs(float(loo_row[0]) - expected_h0) < 1e-5


def test_apply_loo_full_differs_from_cheap_variant() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=0.0)
    user_idx = 0
    listens_per_group = np.array([10.0, 2.0, 2.0])
    cheap = apply_loo_to_user_row(t, user_idx, listens_per_group)
    full = apply_loo_full(t, user_idx, listens_per_group)
    diff = float(np.abs(cheap - full).max())
    assert diff > 1e-4


def test_loo_with_zero_listens_equals_unmodified_row() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=0.0)
    user_idx = 0
    listens_per_group = np.zeros(t.item_group_keys.shape[0], dtype=np.float64)
    loo_row = apply_loo_to_user_row(t, user_idx, listens_per_group)
    np.testing.assert_allclose(loo_row, t.compat[t.user_group_idx[user_idx]], atol=1e-6)


def test_invalid_depth_raises() -> None:
    user_codes, item_codes, M = _make_synthetic()
    with pytest.raises(ValueError, match="depth"):
        build_compatibility_table(user_codes, item_codes, M, du=0, di=1)
    with pytest.raises(ValueError, match="depth"):
        build_compatibility_table(user_codes, item_codes, M, du=1, di=99)


def test_compatibility_table_to_npz_dict_round_trip() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=1.0)
    d = t.to_npz_dict()
    assert d["compat"].shape == t.compat.shape
    assert d["count_gh"].shape == t.count_gh.shape
    assert d["du"][0] == t.du
    assert d["di"][0] == t.di
    assert abs(float(d["alpha"][0]) - t.alpha) < 1e-12


def test_loo_does_not_mutate_source_table() -> None:
    user_codes, item_codes, M = _make_synthetic()
    t = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=0.0)
    snapshot = t.compat.copy()
    listens = np.array([10.0, 2.0, 2.0])
    _ = apply_loo_to_user_row(t, 0, listens)
    np.testing.assert_array_equal(t.compat, snapshot)
