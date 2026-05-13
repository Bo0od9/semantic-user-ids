from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.retrieval.group_retrieval import (
    build_code_groups,
    build_prefix_groups,
    build_user_item_matrix,
    knn_neighbors,
    longest_prefix_match,
    rank_by_groups,
    top_k_in_group,
    top_k_with_tiebreak,
    weighted_multi_level_score,
)
from src.retrieval.leave_one_out import (
    PrefixLOORanker,
    group_count_vector,
    loo_count_vector,
    loo_distinct_vector,
    loo_top_k,
)


def test_top_k_with_tiebreak_orders_by_count_then_id():
    counts = np.array([3, 5, 5, 1, 0, 4], dtype=np.int64)
    items, scores = top_k_with_tiebreak(counts, k=4)
    assert items.tolist() == [1, 2, 5, 0]
    assert scores.tolist() == [5.0, 5.0, 4.0, 3.0]


def test_top_k_with_tiebreak_pads_zero_count_in_id_order():
    counts = np.array([0, 7, 0, 3, 0], dtype=np.int64)
    items, scores = top_k_with_tiebreak(counts, k=4)
    assert items.tolist() == [1, 3, 0, 2]
    assert scores.tolist() == [7.0, 3.0, 0.0, 0.0]


def test_top_k_with_tiebreak_k_larger_than_catalog_returns_all():
    counts = np.array([2, 1, 3], dtype=np.int64)
    items, _ = top_k_with_tiebreak(counts, k=10)
    assert len(items) <= 10
    assert set(items.tolist()) == {0, 1, 2}


def test_build_user_item_matrix_aggregates_listen_counts():
    sequences = {
        10: np.array([0, 0, 1, 2], dtype=np.int64),
        20: np.array([1, 1, 1], dtype=np.int64),
        30: np.array([], dtype=np.int64),
    }
    user_ids = np.array([10, 20, 30], dtype=np.int64)
    M = build_user_item_matrix(sequences, user_ids, n_items=4)
    assert M.shape == (3, 4)
    dense = M.toarray()
    np.testing.assert_array_equal(dense, [[2, 1, 1, 0], [0, 3, 0, 0], [0, 0, 0, 0]])


def test_top_k_in_group_sums_listen_counts():
    sequences = {
        10: np.array([0, 0, 1, 2], dtype=np.int64),
        20: np.array([1, 1, 1, 3], dtype=np.int64),
    }
    user_ids = np.array([10, 20], dtype=np.int64)
    M = build_user_item_matrix(sequences, user_ids, n_items=4)
    items, scores = top_k_in_group(np.array([0, 1], dtype=np.int64), M, k=4)
    assert items.tolist() == [1, 0, 2, 3]
    assert scores.tolist() == [4.0, 2.0, 1.0, 1.0]


def test_top_k_in_group_empty_group_returns_zero_count_padding():
    M = csr_matrix((np.array([], dtype=np.int64),
                    (np.array([], dtype=np.int64), np.array([], dtype=np.int64))),
                   shape=(2, 5))
    items, scores = top_k_in_group(np.array([], dtype=np.int64), M, k=3)
    assert items.tolist() == [0, 1, 2]
    assert scores.tolist() == [0.0, 0.0, 0.0]


def test_build_code_groups_aligns_indices_with_user_id_order():
    train_codes = np.array([
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [9, 9, 9, 9],
    ], dtype=np.int64)
    train_uids = np.array([100, 200, 300], dtype=np.int64)
    groups = build_code_groups(train_codes, train_uids)
    assert tuple(groups[(1, 2, 3, 4)].tolist()) == (0, 1)
    assert tuple(groups[(9, 9, 9, 9)].tolist()) == (2,)
    assert (5, 5, 5, 5) not in groups


def test_knn_neighbors_returns_ids_sorted_by_cosine_descending():
    train_vecs = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ], dtype=np.float32)
    train_uids = np.array([10, 20, 30], dtype=np.int64)
    query_vecs = np.array([[np.cos(np.pi / 6), np.sin(np.pi / 6)]], dtype=np.float32)
    query_uids = np.array([99], dtype=np.int64)
    neigh = knn_neighbors(query_vecs, train_vecs, k=3,
                          query_user_ids=query_uids, train_user_ids=train_uids,
                          exclude_self=True)
    assert neigh.shape == (1, 3)
    assert neigh[0].tolist() == [0, 1, 2]


def test_knn_neighbors_excludes_self_when_query_in_train():
    train_vecs = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.5],
    ], dtype=np.float32)
    train_uids = np.array([10, 20, 30], dtype=np.int64)
    query_vecs = train_vecs[1:2]
    query_uids = np.array([20], dtype=np.int64)
    neigh = knn_neighbors(query_vecs, train_vecs, k=2,
                          query_user_ids=query_uids, train_user_ids=train_uids,
                          exclude_self=True)
    assert neigh.shape == (1, 2)
    assert neigh[0, 0] == 2
    assert neigh[0, 1] == 0


def test_build_prefix_groups_levels_have_correct_keys():
    train_codes = np.array([
        [1, 2, 3, 4],
        [1, 2, 3, 9],
        [1, 2, 9, 9],
        [9, 9, 9, 9],
    ], dtype=np.int64)
    train_uids = np.array([10, 20, 30, 40], dtype=np.int64)
    pg = build_prefix_groups(train_codes, train_uids)
    assert len(pg) == 5
    assert pg[0] == {}
    assert tuple(pg[1][(1,)].tolist()) == (0, 1, 2)
    assert tuple(pg[1][(9,)].tolist()) == (3,)
    assert tuple(pg[3][(1, 2, 3)].tolist()) == (0, 1)
    assert tuple(pg[3][(1, 2, 9)].tolist()) == (2,)
    assert tuple(pg[4][(1, 2, 3, 4)].tolist()) == (0,)
    assert tuple(pg[4][(1, 2, 3, 9)].tolist()) == (1,)


def test_longest_prefix_match_falls_back_to_shorter_prefix():
    train_codes = np.array([
        [1, 2, 3, 4],
        [1, 2, 3, 9],
        [1, 2, 9, 9],
        [9, 9, 9, 9],
    ], dtype=np.int64)
    train_uids = np.array([10, 20, 30, 40], dtype=np.int64)
    pg = build_prefix_groups(train_codes, train_uids)
    train_uid_to_idx = {10: 0, 20: 1, 30: 2, 40: 3}

    query_codes = np.array([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [1, 7, 8, 9],
    ], dtype=np.int64)
    query_uids = np.array([10, 99, 100], dtype=np.int64)

    groups, levels = longest_prefix_match(
        query_codes=query_codes, query_user_ids=query_uids,
        prefix_groups=pg, train_uid_to_idx=train_uid_to_idx,
    )
    assert levels.tolist() == [3, 0, 1]
    assert groups[0].tolist() == [1]
    assert groups[1].size == 0
    assert sorted(groups[2].tolist()) == [0, 1, 2]


def test_longest_prefix_match_respects_min_group_size():
    """If level k has fewer than ``min_group_size`` train users (after self-exclude),"""
    train_codes = np.array([
        [1, 2, 3, 4],
        [1, 2, 9, 9],
        [1, 2, 9, 9],
        [1, 2, 9, 9],
    ], dtype=np.int64)
    train_uids = np.array([10, 20, 30, 40], dtype=np.int64)
    pg = build_prefix_groups(train_codes, train_uids)
    train_uid_to_idx = {10: 0, 20: 1, 30: 2, 40: 3}

    query_codes = np.array([[1, 2, 3, 4]], dtype=np.int64)
    query_uids = np.array([99], dtype=np.int64)

    g_min1, lvl_min1 = longest_prefix_match(
        query_codes, query_uids, pg, train_uid_to_idx, min_group_size=1,
    )
    assert lvl_min1[0] == 4 and g_min1[0].tolist() == [0]

    g_min2, lvl_min2 = longest_prefix_match(
        query_codes, query_uids, pg, train_uid_to_idx, min_group_size=2,
    )
    assert lvl_min2[0] == 2
    assert sorted(g_min2[0].tolist()) == [0, 1, 2, 3]


def test_top_k_with_tiebreak_works_on_float_scores():
    """Same tie-break semantics on float dtype — needed for weighted scoring."""
    counts = np.array([0.3, 0.5, 0.5, 0.1, 0.0, 0.4], dtype=np.float64)
    items, scores = top_k_with_tiebreak(counts, k=4)
    assert items.tolist() == [1, 2, 5, 0]
    np.testing.assert_allclose(scores, [0.5, 0.5, 0.4, 0.3], atol=1e-9)


def test_weighted_multi_level_score_aggregates_levels_with_weights():
    """Weighted aggregation across prefix levels: each level normalized by group"""
    train_codes = np.array([
        [1, 2, 3, 4],
        [1, 2, 3, 9],
        [1, 9, 9, 9],
        [9, 9, 9, 9],
    ], dtype=np.int64)
    train_uids = np.array([10, 20, 30, 40], dtype=np.int64)
    pg = build_prefix_groups(train_codes, train_uids)
    train_uid_to_idx = {10: 0, 20: 1, 30: 2, 40: 3}

    sequences = {
        10: np.array([0, 0], dtype=np.int64),
        20: np.array([1, 1, 1], dtype=np.int64),
        30: np.array([2], dtype=np.int64),
        40: np.array([3, 3, 3, 3], dtype=np.int64),
    }
    M = build_user_item_matrix(sequences, train_uids, n_items=4)

    query_codes = np.array([[1, 2, 3, 4]], dtype=np.int64)
    query_uids = np.array([99], dtype=np.int64)

    weights = np.array([1.0, 1.0, 1.0, 1.0])
    fb = (np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 0, 0, 0], dtype=np.float32))
    items, scores, n_fb, n_used = weighted_multi_level_score(
        query_codes=query_codes, query_user_ids=query_uids,
        prefix_groups=pg, user_item_matrix=M, train_uid_to_idx=train_uid_to_idx,
        weights=weights, k=4, fallback_top_k=fb, normalize_by_group_size=True,
    )
    assert n_fb == 0
    assert n_used.tolist() == [4]
    assert items[0].tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(
        scores[0], [4 + 2/3, 4.0, 1/3, 0.0], atol=1e-6
    )


def test_weighted_multi_level_score_falls_back_when_no_level_matches():
    """If query code matches no prefix at any level → MostPop fallback."""
    train_codes = np.array([[1, 2, 3, 4]], dtype=np.int64)
    train_uids = np.array([10], dtype=np.int64)
    pg = build_prefix_groups(train_codes, train_uids)
    train_uid_to_idx = {10: 0}

    sequences = {10: np.array([0], dtype=np.int64)}
    M = build_user_item_matrix(sequences, train_uids, n_items=4)

    query_codes = np.array([[5, 6, 7, 8]], dtype=np.int64)
    query_uids = np.array([99], dtype=np.int64)

    fb = (np.array([3, 2], dtype=np.int64), np.array([99.0, 88.0], dtype=np.float32))
    items, scores, n_fb, n_used = weighted_multi_level_score(
        query_codes=query_codes, query_user_ids=query_uids,
        prefix_groups=pg, user_item_matrix=M, train_uid_to_idx=train_uid_to_idx,
        weights=np.ones(4), k=2, fallback_top_k=fb, normalize_by_group_size=True,
    )
    assert n_fb == 1
    assert n_used[0] == 0
    assert items[0].tolist() == [3, 2]
    assert scores[0].tolist() == [99.0, 88.0]


def test_weighted_multi_level_score_skips_self_only_levels():
    """Levels whose only train member is the query user collapse after self-exclude."""
    train_codes = np.array([
        [1, 2, 3, 4],
        [1, 9, 9, 9],
    ], dtype=np.int64)
    train_uids = np.array([10, 20], dtype=np.int64)
    pg = build_prefix_groups(train_codes, train_uids)
    train_uid_to_idx = {10: 0, 20: 1}

    sequences = {10: np.array([0, 0], dtype=np.int64), 20: np.array([1], dtype=np.int64)}
    M = build_user_item_matrix(sequences, train_uids, n_items=2)

    query_codes = np.array([[1, 2, 3, 4]], dtype=np.int64)
    query_uids = np.array([10], dtype=np.int64)

    fb = (np.array([0, 1], dtype=np.int64), np.array([0, 0], dtype=np.float32))
    items, scores, n_fb, n_used = weighted_multi_level_score(
        query_codes=query_codes, query_user_ids=query_uids,
        prefix_groups=pg, user_item_matrix=M, train_uid_to_idx=train_uid_to_idx,
        weights=np.array([1.0, 5.0, 5.0, 5.0]), k=2, fallback_top_k=fb,
        normalize_by_group_size=True,
    )
    assert n_fb == 0
    assert n_used[0] == 1
    assert items[0].tolist() == [1, 0]


def test_rank_by_groups_falls_back_for_empty_groups():
    sequences = {
        10: np.array([0, 0, 1], dtype=np.int64),
        20: np.array([2, 3], dtype=np.int64),
    }
    train_uids = np.array([10, 20], dtype=np.int64)
    M = build_user_item_matrix(sequences, train_uids, n_items=4)
    fb = (np.array([3, 2, 1, 0], dtype=np.int64), np.array([10.0, 8.0, 6.0, 4.0], dtype=np.float32))
    groups = [
        np.array([0], dtype=np.int64),
        np.array([], dtype=np.int64),
    ]
    items, scores, n_fb = rank_by_groups(
        query_user_ids=np.array([99, 100], dtype=np.int64),
        groups=groups, user_item_matrix=M, k=4,
        fallback_top_k=fb,
    )
    assert n_fb == 1
    assert items[0].tolist() == [0, 1, 2, 3]
    assert scores[0].tolist() == [2.0, 1.0, 0.0, 0.0]
    assert items[1].tolist() == [3, 2, 1, 0]
    assert scores[1].tolist() == [10.0, 8.0, 6.0, 4.0]




def _toy_loo_setup() -> tuple[csr_matrix, csr_matrix, np.ndarray, dict[int, int]]:
    """Three train users with overlapping prefix; user 10 listens heavily to item 0."""
    sequences = {
        10: np.array([0, 0, 0, 0, 0, 1], dtype=np.int64),
        20: np.array([1, 1, 2], dtype=np.int64),
        30: np.array([2, 3], dtype=np.int64),
    }
    train_uids = np.array([10, 20, 30], dtype=np.int64)
    M = build_user_item_matrix(sequences, train_uids, n_items=4)
    distinct_seqs = {uid: np.unique(arr) for uid, arr in sequences.items()}
    M_distinct = build_user_item_matrix(distinct_seqs, train_uids, n_items=4)
    train_uid_to_idx = {int(u): i for i, u in enumerate(train_uids)}
    return M, M_distinct, train_uids, train_uid_to_idx


def test_loo_top_k_excludes_self_listens():
    M, _, train_uids, uid_to_idx = _toy_loo_setup()
    group_idx = np.array([0, 1, 2], dtype=np.int64)
    counts = group_count_vector(group_idx, M)
    sorted_idx = np.sort(group_idx)

    items_full, _ = top_k_with_tiebreak(counts, k=4)
    assert items_full[0] == 0

    items_loo, scores_loo = loo_top_k(counts, sorted_idx, self_idx=uid_to_idx[10], M=M, k=4)
    assert items_loo[0] != 0
    expected_counts = {0: 0.0, 1: 2.0, 2: 2.0, 3: 1.0}
    for it, sc in zip(items_loo.tolist(), scores_loo.tolist(), strict=True):
        assert sc == expected_counts[it]


def test_loo_count_vector_equivalence_to_explicit_subset():
    """Subtract-method must equal sum over (group \\ {self})."""
    M, _, _, uid_to_idx = _toy_loo_setup()
    group_idx = np.array([0, 1, 2], dtype=np.int64)
    self_idx = uid_to_idx[10]
    sorted_idx = np.sort(group_idx)

    counts = group_count_vector(group_idx, M)
    loo = loo_count_vector(counts, sorted_idx, self_idx, M)

    explicit = group_count_vector(group_idx[group_idx != self_idx], M)
    np.testing.assert_array_equal(loo, explicit)


def test_loo_count_vector_no_op_when_self_not_in_group():
    """If self is not a member, counts must be returned unchanged (NOT subtracted)."""
    M, _, _, uid_to_idx = _toy_loo_setup()
    group_idx = np.array([1, 2], dtype=np.int64)
    sorted_idx = np.sort(group_idx)
    counts = group_count_vector(group_idx, M)
    self_idx = uid_to_idx[10]

    loo = loo_count_vector(counts, sorted_idx, self_idx, M)
    np.testing.assert_array_equal(loo, counts)


def test_loo_distinct_vector_subtracts_one_per_listened_item():
    _, M_distinct, _, uid_to_idx = _toy_loo_setup()
    group_idx = np.array([0, 1, 2], dtype=np.int64)
    sorted_idx = np.sort(group_idx)
    distinct = group_count_vector(group_idx, M_distinct)
    self_idx = uid_to_idx[10]

    loo = loo_distinct_vector(distinct, sorted_idx, self_idx, M_distinct)
    expected = distinct - np.array([1.0, 1.0, 0.0, 0.0])
    np.testing.assert_array_equal(loo, np.maximum(expected, 0.0))


def test_prefix_loo_ranker_cache_correctness_two_users_same_prefix():
    """Regression test: two queries sharing a prefix must NOT receive the same top-K"""
    M, M_distinct, train_uids, uid_to_idx = _toy_loo_setup()
    train_codes = np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int64)
    prefix_groups = build_prefix_groups(train_codes, train_uids)

    ranker = PrefixLOORanker(prefix_groups, M, M_distinct, uid_to_idx)
    fb = (np.array([3, 2, 1, 0], dtype=np.int64),
          np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32))

    qids = np.array([10, 20], dtype=np.int64)
    qcodes = np.array([[0, 1], [0, 2]], dtype=np.int64)
    items, _, sizes = ranker.rank(qids, qcodes, depth=1, k=4, fallback=fb)
    assert sizes.tolist() == [2, 2]
    assert not np.array_equal(items[0], items[1])


def test_prefix_loo_ranker_singleton_falls_back():
    """Group of {self} after LOO is empty → fallback fires."""
    M, M_distinct, train_uids, uid_to_idx = _toy_loo_setup()
    train_codes = np.array([[9, 0], [0, 0], [0, 1]], dtype=np.int64)
    prefix_groups = build_prefix_groups(train_codes, train_uids)
    ranker = PrefixLOORanker(prefix_groups, M, M_distinct, uid_to_idx)
    fb = (np.array([3, 2, 1, 0], dtype=np.int64),
          np.array([99.0, 88.0, 77.0, 66.0], dtype=np.float32))

    qids = np.array([10], dtype=np.int64)
    qcodes = np.array([[9, 0]], dtype=np.int64)
    items, scores, sizes = ranker.rank(qids, qcodes, depth=1, k=4, fallback=fb)
    assert sizes[0] == 0
    np.testing.assert_array_equal(items[0], fb[0])
    np.testing.assert_array_equal(scores[0], fb[1])


def test_prefix_loo_ranker_score_vector_distinct_consistent_with_loo_distinct():
    M, M_distinct, train_uids, uid_to_idx = _toy_loo_setup()
    train_codes = np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int64)
    prefix_groups = build_prefix_groups(train_codes, train_uids)
    ranker = PrefixLOORanker(prefix_groups, M, M_distinct, uid_to_idx)

    score_vec, eff = ranker.score_vector_distinct(uid=10, code=np.array([0, 1]), depth=1)
    assert eff == 2
    expected = np.array([0.0, 1.0, 2.0, 1.0])
    np.testing.assert_array_equal(score_vec, expected)
