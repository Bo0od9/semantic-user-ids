from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.retrieval.leave_one_out import PrefixLOORanker
from src.semantic_stats.loo_counts import (
    CompatibilityRow,
    FallbackResolver,
    SmoothingPolicy,
    ThresholdPolicy,
    build_compatibility_table,
    candidate_generation_guard,
    loo_compatibility_row,
)


def _make_case(
    *,
    n_users: int,
    n_items: int,
    counts: dict[tuple[int, int], int],
    distinct: dict[tuple[int, int], int] | None = None,
    prefix_groups: list[dict[tuple[int, ...], np.ndarray]] | None = None,
    uid_to_idx: dict[int, int] | None = None,
) -> tuple[PrefixLOORanker, FallbackResolver]:
    """Build a synthetic ``PrefixLOORanker`` + ``FallbackResolver``."""
    rows, cols, data = [], [], []
    for (u, it), c in counts.items():
        rows.append(u)
        cols.append(it)
        data.append(c)
    M = csr_matrix(
        (np.asarray(data, dtype=np.int64),
         (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(n_users, n_items),
    )
    if distinct is None:
        distinct_dict = {(u, it): 1 if c > 0 else 0 for (u, it), c in counts.items()}
    else:
        distinct_dict = distinct
    drows, dcols, ddata = [], [], []
    for (u, it), c in distinct_dict.items():
        if c == 0:
            continue
        drows.append(u)
        dcols.append(it)
        ddata.append(c)
    M_distinct = csr_matrix(
        (np.asarray(ddata, dtype=np.int64),
         (np.asarray(drows, dtype=np.int64), np.asarray(dcols, dtype=np.int64))),
        shape=(n_users, n_items),
    )
    if prefix_groups is None:
        prefix_groups = [{}, {(0,): np.arange(n_users, dtype=np.int64)}]
    elif len(prefix_groups) == 0 or prefix_groups[0] != {}:
        prefix_groups = [{}] + list(prefix_groups)
    if uid_to_idx is None:
        uid_to_idx = {i: i for i in range(n_users)}
    ranker = PrefixLOORanker(prefix_groups, M, M_distinct, uid_to_idx)
    mostpop = np.asarray(M_distinct.sum(axis=0)).flatten().astype(np.float64)
    resolver = FallbackResolver(n_items=n_items, mostpop=mostpop)
    return ranker, resolver




def test_loo_singleton_group_returns_fallback_when_self_excluded() -> None:
    n_items = 4
    counts = {(0, 0): 3, (0, 1): 1, (1, 2): 5, (2, 3): 2}
    prefix_groups = [
        {(0, 0): np.array([0], dtype=np.int64)},
    ]
    ranker, resolver = _make_case(
        n_users=3, n_items=n_items, counts=counts, prefix_groups=prefix_groups,
    )
    code = np.array([0, 0], dtype=np.int64)
    row = loo_compatibility_row(
        ranker,
        uid=0,
        code=code,
        depth=1,
        threshold=ThresholdPolicy(min_group_size=1, fallback="mostpop"),
        resolver=resolver,
    )
    assert isinstance(row, CompatibilityRow)
    assert row.eff_group_size == 0
    assert row.policy_reason == "fallback"
    np.testing.assert_array_equal(row.score_vec, resolver.mostpop)




def test_loo_non_singleton_group_drops_self_row() -> None:
    n_items = 5
    counts = {
        (0, 0): 1, (0, 1): 2,
        (1, 0): 4, (1, 2): 3,
        (2, 1): 5, (2, 3): 1,
        (3, 4): 9,
    }
    prefix_groups = [
        {(0,): np.array([0, 1, 2], dtype=np.int64)},
    ]
    ranker, resolver = _make_case(
        n_users=4, n_items=n_items, counts=counts, prefix_groups=prefix_groups,
    )
    code = np.array([0], dtype=np.int64)
    row = loo_compatibility_row(
        ranker,
        uid=0,
        code=code,
        depth=1,
        threshold=ThresholdPolicy(min_group_size=1, fallback="mostpop"),
        resolver=resolver,
    )
    expected_distinct = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(row.score_vec, expected_distinct)
    assert row.eff_group_size == 2
    assert row.policy_reason == "primary"




def test_loo_distinct_clipping_does_not_overcorrect() -> None:
    n_items = 3
    counts = {(0, 0): 1, (0, 1): 1, (1, 0): 1, (2, 2): 1}
    distinct = {(0, 0): 1, (0, 1): 1, (1, 0): 1, (2, 2): 1}
    prefix_groups = [{(0,): np.array([0, 1, 2], dtype=np.int64)}]
    ranker, _ = _make_case(
        n_users=3, n_items=n_items, counts=counts, distinct=distinct,
        prefix_groups=prefix_groups,
    )
    code = np.array([0], dtype=np.int64)
    score_vec, eff = ranker.score_vector_distinct(uid=0, code=code, depth=1)
    assert (score_vec >= 0).all(), f"clipping failed: {score_vec}"
    expected = np.array([1.0, 0.0, 1.0])
    np.testing.assert_array_equal(score_vec, expected)
    assert eff == 2




def test_multi_level_prefix_table_levels_used() -> None:
    """Threshold rejection at deeper depth must back off to a shallower one."""
    n_items = 4
    counts = {(u, u % n_items): 1 for u in range(10)}
    prefix_groups = [
        {(0,): np.arange(10, dtype=np.int64)},
        {
            (0, 0): np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
            (0, 1): np.array([6, 7, 8, 9], dtype=np.int64),
        },
        {
            (0, 0, 0): np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
            (0, 1, 0): np.array([6], dtype=np.int64),
            (0, 1, 1): np.array([7, 8, 9], dtype=np.int64),
        },
    ]
    ranker, resolver = _make_case(
        n_users=10, n_items=n_items, counts=counts, prefix_groups=prefix_groups,
    )
    uids = np.array([0, 6], dtype=np.int64)
    codes = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
        ],
        dtype=np.int64,
    )
    threshold = ThresholdPolicy(min_group_size=2, fallback="mostpop")
    scores, eff_sizes, levels = build_compatibility_table(
        uids,
        codes,
        ranker,
        depths=[3, 2, 1],
        threshold=threshold,
        resolver=resolver,
    )
    assert levels[0] == 3, f"uid=0 should hit deepest prefix; got level {levels[0]}"
    assert levels[1] == 2, (
        f"uid=6 has singleton at depth 3 → must fall back to depth 2; got {levels[1]}"
    )
    assert eff_sizes[0] == 5
    assert eff_sizes[1] == 3




def test_candidate_generation_guard_self_never_in_top_k() -> None:
    n_items = 5
    counts = {
        (0, 4): 100,
        (1, 0): 3,
        (2, 0): 4,
        (3, 1): 2,
    }
    prefix_groups = [{(0,): np.array([0, 1, 2, 3], dtype=np.int64)}]
    ranker, _ = _make_case(
        n_users=4, n_items=n_items, counts=counts, prefix_groups=prefix_groups,
    )
    code = np.array([0], dtype=np.int64)
    fb_items = np.zeros(2, dtype=np.int64)
    fb_scores = np.zeros(2, dtype=np.float32)
    items, scores = candidate_generation_guard(
        ranker, uid=0, code=code, depth=1, k=2, fallback=(fb_items, fb_scores),
    )
    assert 4 not in items.tolist()




def test_catboost_interaction_features_match_score_vector_distinct() -> None:
    n_items = 4
    counts = {
        (0, 0): 2, (0, 2): 1,
        (1, 0): 1, (1, 1): 3,
        (2, 1): 1, (2, 3): 4,
        (3, 0): 5,
    }
    prefix_groups = [{(0,): np.array([0, 1, 2, 3], dtype=np.int64)}]
    ranker, resolver = _make_case(
        n_users=4, n_items=n_items, counts=counts, prefix_groups=prefix_groups,
    )
    code = np.array([0], dtype=np.int64)
    direct, eff = ranker.score_vector_distinct(uid=1, code=code, depth=1)
    row = loo_compatibility_row(
        ranker,
        uid=1,
        code=code,
        depth=1,
        smoothing=SmoothingPolicy(kind="none"),
        threshold=ThresholdPolicy(min_group_size=0, fallback="mostpop"),
        resolver=resolver,
    )
    np.testing.assert_array_equal(row.score_vec, direct.astype(np.float64))
    assert row.eff_group_size == eff
    assert row.policy_reason == "primary"




def test_smoothing_laplace_preserves_relative_order() -> None:
    counts = np.array([10.0, 5.0, 1.0, 0.0])
    smoothed = SmoothingPolicy(kind="laplace", alpha=1.0).apply(counts, group_size=8)
    raw_order = np.argsort(-counts, kind="stable")
    smoothed_order = np.argsort(-smoothed, kind="stable")
    np.testing.assert_array_equal(raw_order, smoothed_order)




def test_threshold_policy_skip_marks_policy_reason_correctly() -> None:
    n_items = 3
    counts = {(0, 0): 1}
    prefix_groups = [{(0,): np.array([0], dtype=np.int64)}]
    ranker, resolver = _make_case(
        n_users=1, n_items=n_items, counts=counts, prefix_groups=prefix_groups,
    )
    code = np.array([0], dtype=np.int64)
    row = loo_compatibility_row(
        ranker,
        uid=0,
        code=code,
        depth=1,
        threshold=ThresholdPolicy(min_group_size=5, fallback="skip"),
        resolver=resolver,
    )
    assert row.policy_reason == "backed_off"
    np.testing.assert_array_equal(row.score_vec, np.zeros(n_items, dtype=np.float64))


def test_smoothing_dirichlet_requires_prior() -> None:
    counts = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="prior"):
        SmoothingPolicy(kind="dirichlet", alpha=1.0).apply(counts, group_size=3)
