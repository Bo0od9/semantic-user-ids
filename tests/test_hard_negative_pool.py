from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from src.catboost_ranker.sasrec_scores import SasrecScoreProvider
from src.data import ItemIdMap
from src.retrieval.hard_negatives import (
    build_hard_negative_pool,
    sample_hard_negatives_for_positives,
)


@pytest.fixture
def tiny_provider(tmp_path: Path) -> tuple[SasrecScoreProvider, np.ndarray]:
    """Build a synthetic split-aware provider with controllable scores."""
    base = tmp_path / "user_vectors" / "fake_run"
    base.mkdir(parents=True, exist_ok=True)

    all_uids = np.array([10, 20, 30, 40], dtype=np.int64)

    train_uids = np.array([10, 20, 30, 40], dtype=np.int64)
    train_vecs = np.array(
        [
            [5.0, 4.0, 3.0, 2.0, 1.0],
            [1.0, 5.0, 4.0, 3.0, 2.0],
            [2.0, 1.0, 5.0, 4.0, 3.0],
            [3.0, 2.0, 1.0, 5.0, 4.0],
        ],
        dtype=np.float32,
    )

    val_uids = np.array([10, 20, 30], dtype=np.int64)
    val_vecs = np.zeros((3, 5), dtype=np.float32)
    val_vecs[0, 4] = 10.0

    test_uids = np.array([10, 20], dtype=np.int64)
    test_vecs = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )

    np.save(base / "train_user_ids.npy", train_uids)
    np.save(base / "train_vecs.npy", train_vecs)
    np.save(base / "val_user_ids.npy", val_uids)
    np.save(base / "val_vecs.npy", val_vecs)
    np.save(base / "test_user_ids.npy", test_uids)
    np.save(base / "test_vecs.npy", test_vecs)

    item_matrix = np.eye(5, dtype=np.float32)
    np.save(base / "item_matrix.npy", item_matrix)

    item_map = ItemIdMap(dense_to_raw=np.arange(5, dtype=np.int64) + 100)
    provider = SasrecScoreProvider(
        run_name="fake_run",
        all_uids=all_uids,
        item_id_map=item_map,
        base_dir=tmp_path / "user_vectors",
    )
    return provider, all_uids


def test_build_pool_shape_and_dtype(tiny_provider):
    provider, _ = tiny_provider
    pool = build_hard_negative_pool(
        provider=provider,
        split="train",
        user_rows=np.array([0, 1, 2, 3], dtype=np.int64),
        top_m=3,
    )
    assert pool.shape == (4, 3)
    assert pool.dtype == np.int64


def test_build_pool_top_m_train_state(tiny_provider):
    """User 10 in train-state should rank item 0 first (score 5), then item 1 (score 4)."""
    provider, _ = tiny_provider
    pool = build_hard_negative_pool(
        provider=provider,
        split="train",
        user_rows=np.array([0], dtype=np.int64),
        top_m=5,
    )
    np.testing.assert_array_equal(pool[0], np.array([0, 1, 2, 3, 4], dtype=np.int64))


def test_build_pool_val_state_routes_correctly(tiny_provider):
    """Val-state for uid 10 ranks item 4 first (we set val_vecs[0, 4] = 10)."""
    provider, _ = tiny_provider
    pool = build_hard_negative_pool(
        provider=provider,
        split="val",
        user_rows=np.array([0], dtype=np.int64),
        top_m=5,
    )
    assert int(pool[0, 0]) == 4


def test_build_pool_tie_break_by_item_id():
    """All-zero scores must tie-break by item_id ASC."""
    rng = np.random.default_rng(0)
    n_users, n_items, d = 1, 6, 3

    class ZeroProvider:
        def __init__(self):
            self._n_items = n_items

        @property
        def item_matrix(self):
            return np.zeros((n_items, d), dtype=np.float32)

        def score_full_catalog(self, split: str, u_rows: np.ndarray) -> np.ndarray:
            return np.zeros((u_rows.shape[0], n_items), dtype=np.float32)

    out = build_hard_negative_pool(
        provider=ZeroProvider(),
        split="train",
        user_rows=np.array([0], dtype=np.int64),
        top_m=4,
    )
    np.testing.assert_array_equal(out[0], np.array([0, 1, 2, 3], dtype=np.int64))


def test_build_pool_exclude_seen_csr(tiny_provider):
    """An item marked as seen must not appear in the top-M."""
    provider, all_uids = tiny_provider
    seen = sp.lil_matrix((all_uids.shape[0], provider.item_matrix.shape[0]), dtype=np.int8)
    seen[0, 0] = 1
    seen_csr = seen.tocsr()
    pool = build_hard_negative_pool(
        provider=provider,
        split="train",
        user_rows=np.array([0], dtype=np.int64),
        top_m=4,
        exclude_seen_csr=seen_csr,
    )
    assert 0 not in pool[0].tolist()
    assert int(pool[0, 0]) == 1


def test_build_pool_fail_fast_on_missing_uid(tiny_provider):
    """User 40 is absent in test state — requesting it must raise."""
    provider, _ = tiny_provider
    with pytest.raises(RuntimeError):
        build_hard_negative_pool(
            provider=provider,
            split="test",
            user_rows=np.array([3], dtype=np.int64),
            top_m=3,
        )


def test_build_pool_top_m_validation():
    class P:
        item_matrix = np.zeros((3, 2), dtype=np.float32)

        def score_full_catalog(self, split, u_rows):
            return np.zeros((u_rows.shape[0], 3), dtype=np.float32)

    with pytest.raises(ValueError):
        build_hard_negative_pool(
            provider=P(), split="train",
            user_rows=np.array([0]), top_m=0,
        )
    with pytest.raises(ValueError):
        build_hard_negative_pool(
            provider=P(), split="train",
            user_rows=np.array([0]), top_m=10,
        )


def test_sample_negatives_excludes_positive():
    pool = np.array(
        [
            [3, 1, 4, 2, 0],
            [0, 1, 2, 3, 4],
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(0)
    out = sample_hard_negatives_for_positives(
        pool=pool,
        pool_user_index=np.array([0, 1, 0], dtype=np.int64),
        positive_items=np.array([3, 0, 1], dtype=np.int64),
        n_negatives=3,
        rng=rng,
    )
    assert out.shape == (3, 3)
    assert 3 not in out[0].tolist()
    assert 0 not in out[1].tolist()
    assert 1 not in out[2].tolist()
    for r in range(3):
        assert len(set(out[r].tolist())) == 3


def test_sample_negatives_raises_when_pool_too_small():
    pool = np.array([[0, 1, 2]], dtype=np.int64)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_hard_negatives_for_positives(
            pool=pool,
            pool_user_index=np.array([0], dtype=np.int64),
            positive_items=np.array([0], dtype=np.int64),
            n_negatives=3,
            rng=rng,
        )


def test_sample_negatives_reproducible_under_seed():
    pool = np.array([[5, 3, 7, 1, 9, 0, 4, 8, 2, 6]], dtype=np.int64)
    rng_a = np.random.default_rng(123)
    out_a = sample_hard_negatives_for_positives(
        pool=pool,
        pool_user_index=np.array([0], dtype=np.int64),
        positive_items=np.array([5], dtype=np.int64),
        n_negatives=4,
        rng=rng_a,
    )
    rng_b = np.random.default_rng(123)
    out_b = sample_hard_negatives_for_positives(
        pool=pool,
        pool_user_index=np.array([0], dtype=np.int64),
        positive_items=np.array([5], dtype=np.int64),
        n_negatives=4,
        rng=rng_b,
    )
    np.testing.assert_array_equal(out_a, out_b)


def test_sample_negatives_with_user_all_positives_excludes_full_set():
    """When user_all_positives is provided, every item in the user's forbidden"""
    pool = np.array([[3, 5, 7, 1, 9, 0]], dtype=np.int64)
    user_all = {0: np.array([3, 5, 7], dtype=np.int64)}
    rng = np.random.default_rng(0)
    out = sample_hard_negatives_for_positives(
        pool=pool,
        pool_user_index=np.array([0, 0], dtype=np.int64),
        positive_items=np.array([3, 5], dtype=np.int64),
        n_negatives=3,
        rng=rng,
        user_all_positives=user_all,
    )
    forbidden = {3, 5, 7}
    for r in range(2):
        assert not (set(out[r].tolist()) & forbidden), (
            f"row {r} negatives {out[r].tolist()} intersect forbidden "
            f"set {forbidden}"
        )
    assert set(out[0].tolist()) == {0, 1, 9}
    assert set(out[1].tolist()) == {0, 1, 9}


def test_sample_negatives_default_is_bitwise_identical_when_user_all_positives_none():
    """The new kwarg defaults to None; under None the per-row mask reduces to"""
    pool = np.array([[5, 3, 7, 1, 9, 0, 4, 8, 2, 6]], dtype=np.int64)
    pool_user_index = np.array([0, 0, 0], dtype=np.int64)
    positives = np.array([5, 3, 7], dtype=np.int64)
    rng_default = np.random.default_rng(123)
    rng_none = np.random.default_rng(123)
    out_default = sample_hard_negatives_for_positives(
        pool=pool,
        pool_user_index=pool_user_index,
        positive_items=positives,
        n_negatives=4,
        rng=rng_default,
    )
    out_none = sample_hard_negatives_for_positives(
        pool=pool,
        pool_user_index=pool_user_index,
        positive_items=positives,
        n_negatives=4,
        rng=rng_none,
        user_all_positives=None,
    )
    np.testing.assert_array_equal(out_default, out_none)
