from __future__ import annotations

import numpy as np

from src.utils.random_hash_codes import _build_uid_stable_random_hash_split_codes


BRANCHING = (16, 8, 8)


def _index_by_uid(uids: np.ndarray, codes: np.ndarray) -> dict[int, np.ndarray]:
    return {int(uid): codes[i] for i, uid in enumerate(uids)}


def test_same_uid_same_code_across_splits() -> None:
    train_uids = np.array([1, 2, 3, 7], dtype=np.int64)
    split_uids = {
        "val": np.array([2, 4], dtype=np.int64),
        "test": np.array([1, 4, 5], dtype=np.int64),
    }

    train_codes, split_codes = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids=split_uids,
        branching=BRANCHING,
        seed=42,
    )

    by_train = _index_by_uid(train_uids, train_codes)
    by_val = _index_by_uid(split_uids["val"], split_codes["val"])
    by_test = _index_by_uid(split_uids["test"], split_codes["test"])

    np.testing.assert_array_equal(by_train[1], by_test[1])
    np.testing.assert_array_equal(by_train[2], by_val[2])
    np.testing.assert_array_equal(by_val[4], by_test[4])


def test_codes_within_branching_range() -> None:
    train_uids = np.array([1, 2, 3, 7], dtype=np.int64)
    split_uids = {
        "val": np.array([2, 4], dtype=np.int64),
        "test": np.array([1, 4, 5], dtype=np.int64),
    }

    train_codes, split_codes = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids=split_uids,
        branching=BRANCHING,
        seed=42,
    )

    for codes in (train_codes, split_codes["val"], split_codes["test"]):
        assert codes.dtype == np.int64
        assert codes.shape[1] == len(BRANCHING)
        for d, K_d in enumerate(BRANCHING):
            col = codes[:, d]
            assert col.min() >= 0
            assert col.max() < K_d


def test_different_seed_changes_mapping_for_some_uids() -> None:
    train_uids = np.arange(0, 200, dtype=np.int64)
    split_uids = {
        "val": np.arange(150, 220, dtype=np.int64),
        "test": np.arange(180, 260, dtype=np.int64),
    }

    train_codes_a, _ = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids=split_uids,
        branching=BRANCHING,
        seed=42,
    )
    train_codes_b, _ = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids=split_uids,
        branching=BRANCHING,
        seed=43,
    )

    assert not np.array_equal(train_codes_a, train_codes_b)


def test_split_uid_order_does_not_change_per_uid_mapping() -> None:
    train_uids = np.array([10, 20, 30], dtype=np.int64)
    test_uids = np.array([10, 20, 30, 40], dtype=np.int64)
    test_uids_shuffled = test_uids[::-1].copy()

    _, split_codes_asc = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids={"test": test_uids},
        branching=BRANCHING,
        seed=7,
    )
    _, split_codes_desc = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids={"test": test_uids_shuffled},
        branching=BRANCHING,
        seed=7,
    )

    by_asc = _index_by_uid(test_uids, split_codes_asc["test"])
    by_desc = _index_by_uid(test_uids_shuffled, split_codes_desc["test"])
    for uid in test_uids.tolist():
        np.testing.assert_array_equal(by_asc[uid], by_desc[uid])


def test_val_or_test_only_uid_still_gets_stable_code() -> None:
    train_uids = np.array([1, 2, 3], dtype=np.int64)
    split_uids = {
        "val": np.array([4, 5, 6], dtype=np.int64),
        "test": np.array([4, 7, 8], dtype=np.int64),
    }

    _, split_codes = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids=split_uids,
        branching=BRANCHING,
        seed=99,
    )

    val_by_uid = _index_by_uid(split_uids["val"], split_codes["val"])
    test_by_uid = _index_by_uid(split_uids["test"], split_codes["test"])

    np.testing.assert_array_equal(val_by_uid[4], test_by_uid[4])


def test_disjoint_split_uids_get_stable_codes_each() -> None:
    train_uids = np.array([1, 2], dtype=np.int64)
    split_uids = {"val": np.array([3, 4], dtype=np.int64)}

    train_codes, split_codes = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids=split_uids,
        branching=BRANCHING,
        seed=1,
    )

    assert train_codes.shape == (2, len(BRANCHING))
    assert split_codes["val"].shape == (2, len(BRANCHING))

    train_codes_2, split_codes_2 = _build_uid_stable_random_hash_split_codes(
        train_uids=train_uids,
        split_uids=split_uids,
        branching=BRANCHING,
        seed=1,
    )
    np.testing.assert_array_equal(train_codes, train_codes_2)
    np.testing.assert_array_equal(split_codes["val"], split_codes_2["val"])
