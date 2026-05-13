from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.catboost_ranker.listwise_dataset import build_listwise_training_frame
from src.catboost_ranker.sasrec_scores import SasrecScoreProvider
from src.data import ItemIdMap


def _write_parquet(path: Path, uids: list[int], items: list[int]) -> None:
    pl.DataFrame({"uid": uids, "item_id": items}).write_parquet(path)


def _make_provider(tmp_path: Path) -> tuple[SasrecScoreProvider, ItemIdMap, np.ndarray]:
    base = tmp_path / "uv" / "fake"
    base.mkdir(parents=True, exist_ok=True)
    all_uids = np.array([10, 20, 30], dtype=np.int64)
    train_vecs = np.array(
        [
            [10.0, 5.0, 1.0, 0.0],
            [1.0, 10.0, 5.0, 0.0],
            [0.0, 1.0, 5.0, 10.0],
        ],
        dtype=np.float32,
    )
    val_vecs = np.array(
        [
            [0.0, 0.0, 10.0, 0.0],
            [1.0, 10.0, 5.0, 0.0],
            [0.0, 1.0, 5.0, 10.0],
        ],
        dtype=np.float32,
    )
    test_vecs = train_vecs.copy()
    item_matrix = np.eye(4, dtype=np.float32)

    np.save(base / "train_user_ids.npy", all_uids)
    np.save(base / "train_vecs.npy", train_vecs)
    np.save(base / "val_user_ids.npy", all_uids)
    np.save(base / "val_vecs.npy", val_vecs)
    np.save(base / "test_user_ids.npy", all_uids)
    np.save(base / "test_vecs.npy", test_vecs)
    np.save(base / "item_matrix.npy", item_matrix)

    raw_ids = np.array([100, 200, 300, 400], dtype=np.int64)
    item_map = ItemIdMap(dense_to_raw=raw_ids)
    provider = SasrecScoreProvider(
        run_name="fake",
        all_uids=all_uids,
        item_id_map=item_map,
        base_dir=tmp_path / "uv",
    )
    return provider, item_map, all_uids


def test_listwise_frame_basic_structure(tmp_path: Path):
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}

    parquet = tmp_path / "train.parquet"
    _write_parquet(parquet, uids=[10, 20], items=[100, 200])

    uids, items, labels, group_ids = build_listwise_training_frame(
        split_parquet=parquet,
        item_id_map=item_map,
        sasrec_provider=provider,
        uid_to_row=uid_to_row,
        split="train",
        n_positives=10,
        n_negatives=2,
        top_m_hard_neg=4,
        seed=42,
    )

    n_pos = 2
    group_size = 3
    assert uids.shape == (n_pos * group_size,)
    assert items.shape == uids.shape
    assert labels.shape == uids.shape
    assert group_ids.shape == uids.shape
    for g in range(n_pos):
        offs = g * group_size
        assert labels[offs] == 1.0
        for k in range(1, group_size):
            assert labels[offs + k] == 0.0


def test_groups_contiguous_and_distinct(tmp_path: Path):
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    parquet = tmp_path / "train.parquet"
    _write_parquet(parquet, uids=[10, 20, 30], items=[100, 200, 300])

    _, _, _, group_ids = build_listwise_training_frame(
        split_parquet=parquet,
        item_id_map=item_map,
        sasrec_provider=provider,
        uid_to_row=uid_to_row,
        split="train",
        n_positives=10,
        n_negatives=2,
        top_m_hard_neg=4,
        seed=0,
    )
    n_runs = 1 + int((np.diff(group_ids) != 0).sum())
    assert n_runs == int(np.unique(group_ids).size)
    assert n_runs == 3


def test_positive_never_reappears_as_negative(tmp_path: Path):
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    parquet = tmp_path / "train.parquet"
    _write_parquet(parquet, uids=[10, 20, 30], items=[100, 200, 300])

    _, items, labels, group_ids = build_listwise_training_frame(
        split_parquet=parquet,
        item_id_map=item_map,
        sasrec_provider=provider,
        uid_to_row=uid_to_row,
        split="train",
        n_positives=10,
        n_negatives=3,
        top_m_hard_neg=4,
        seed=1,
    )
    for g in np.unique(group_ids):
        mask = group_ids == g
        rows_items = items[mask]
        rows_labels = labels[mask]
        pos_item = rows_items[np.argmax(rows_labels)]
        neg_items = rows_items[rows_labels == 0.0]
        assert pos_item not in neg_items.tolist()


def test_split_routing_train_vs_val(tmp_path: Path):
    """Hard-neg pool for uid 10 differs across train and val states."""
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    parquet_train = tmp_path / "train.parquet"
    _write_parquet(parquet_train, uids=[10], items=[100])
    parquet_val = tmp_path / "val.parquet"
    _write_parquet(parquet_val, uids=[10], items=[100])

    _, items_tr, _, _ = build_listwise_training_frame(
        split_parquet=parquet_train,
        item_id_map=item_map, sasrec_provider=provider, uid_to_row=uid_to_row,
        split="train", n_positives=10, n_negatives=2,
        top_m_hard_neg=4, seed=7,
    )
    _, items_va, _, _ = build_listwise_training_frame(
        split_parquet=parquet_val,
        item_id_map=item_map, sasrec_provider=provider, uid_to_row=uid_to_row,
        split="val", n_positives=10, n_negatives=2,
        top_m_hard_neg=4, seed=7,
    )
    assert not np.array_equal(items_tr, items_va)


def test_cold_start_items_dropped(tmp_path: Path):
    """Items not in ItemIdMap.dense_to_raw must be silently dropped."""
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    parquet = tmp_path / "train.parquet"
    _write_parquet(parquet, uids=[10, 20], items=[99999, 200])

    _, items, _, group_ids = build_listwise_training_frame(
        split_parquet=parquet,
        item_id_map=item_map, sasrec_provider=provider, uid_to_row=uid_to_row,
        split="train", n_positives=10, n_negatives=2,
        top_m_hard_neg=4, seed=0,
    )
    assert int(np.unique(group_ids).size) == 1
    assert items.shape[0] == 3


def test_reproducible_with_fixed_seed(tmp_path: Path):
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    parquet = tmp_path / "train.parquet"
    _write_parquet(parquet, uids=[10, 20, 30], items=[100, 200, 300])

    a = build_listwise_training_frame(
        split_parquet=parquet,
        item_id_map=item_map, sasrec_provider=provider, uid_to_row=uid_to_row,
        split="train", n_positives=10, n_negatives=2,
        top_m_hard_neg=4, seed=12345,
    )
    b = build_listwise_training_frame(
        split_parquet=parquet,
        item_id_map=item_map, sasrec_provider=provider, uid_to_row=uid_to_row,
        split="train", n_positives=10, n_negatives=2,
        top_m_hard_neg=4, seed=12345,
    )
    for arr_a, arr_b in zip(a, b, strict=True):
        np.testing.assert_array_equal(arr_a, arr_b)


def test_top_m_must_exceed_n_negatives(tmp_path: Path):
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    parquet = tmp_path / "train.parquet"
    _write_parquet(parquet, uids=[10], items=[100])
    with pytest.raises(ValueError):
        build_listwise_training_frame(
            split_parquet=parquet,
            item_id_map=item_map, sasrec_provider=provider, uid_to_row=uid_to_row,
            split="train", n_positives=10, n_negatives=4,
            top_m_hard_neg=4, seed=0,
        )




def test_exclude_all_user_positives_drops_extra_positives(tmp_path: Path):
    """When exclude_all_user_positives=True, every known positive of the"""
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    train_parquet = tmp_path / "train.parquet"
    val_parquet = tmp_path / "val.parquet"
    test_parquet = tmp_path / "test.parquet"
    _write_parquet(train_parquet, uids=[10, 10], items=[100, 200])
    _write_parquet(val_parquet, uids=[10], items=[300])
    _write_parquet(test_parquet, uids=[20], items=[200])

    _, items, labels, group_ids = build_listwise_training_frame(
        split_parquet=train_parquet,
        item_id_map=item_map,
        sasrec_provider=provider,
        uid_to_row=uid_to_row,
        split="train",
        n_positives=10,
        n_negatives=1,
        top_m_hard_neg=4,
        seed=42,
        exclude_all_user_positives=True,
        all_split_parquets=(train_parquet, val_parquet, test_parquet),
    )
    assert int(np.unique(group_ids).size) == 2
    for g in np.unique(group_ids):
        mask = group_ids == g
        row_items = items[mask]
        row_labels = labels[mask]
        neg = row_items[row_labels == 0.0]
        assert neg.shape == (1,)
        assert int(neg[0]) == 3, (
            f"group {g}: negative {neg.tolist()} should be dense item 3 "
            f"(the only non-positive item left)"
        )


def test_default_behaviour_unchanged_when_exclude_off(tmp_path: Path):
    """Without exclude_all_user_positives the new kwarg does not perturb"""
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    parquet = tmp_path / "train.parquet"
    _write_parquet(parquet, uids=[10, 20, 30], items=[100, 200, 300])

    common = {
        "split_parquet": parquet,
        "item_id_map": item_map,
        "sasrec_provider": provider,
        "uid_to_row": uid_to_row,
        "split": "train",
        "n_positives": 10,
        "n_negatives": 2,
        "top_m_hard_neg": 4,
        "seed": 1,
    }
    a = build_listwise_training_frame(**common)
    b = build_listwise_training_frame(**common, exclude_all_user_positives=False)
    for arr_a, arr_b in zip(a, b, strict=True):
        np.testing.assert_array_equal(arr_a, arr_b)


def test_raises_when_pool_too_small_after_excluding_all_positives(tmp_path: Path):
    """If the per-user positives consume nearly the entire top-M pool,"""
    provider, item_map, all_uids = _make_provider(tmp_path)
    uid_to_row = {int(u): i for i, u in enumerate(all_uids.tolist())}
    train_parquet = tmp_path / "train.parquet"
    val_parquet = tmp_path / "val.parquet"
    test_parquet = tmp_path / "test.parquet"
    _write_parquet(train_parquet, uids=[10], items=[100])
    _write_parquet(val_parquet, uids=[10, 10], items=[200, 300])
    _write_parquet(test_parquet, uids=[10], items=[400])
    with pytest.raises(RuntimeError, match="Increase top_m_hard_neg"):
        build_listwise_training_frame(
            split_parquet=train_parquet,
            item_id_map=item_map,
            sasrec_provider=provider,
            uid_to_row=uid_to_row,
            split="train",
            n_positives=10,
            n_negatives=2,
            top_m_hard_neg=4,
            seed=0,
            exclude_all_user_positives=True,
            all_split_parquets=(train_parquet, val_parquet, test_parquet),
        )
