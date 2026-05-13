from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from src.catboost_ranker.interactions import (
    CATEGORICAL_FEATURES,
    InteractionConfig,
    InteractionFeatureBuilder,
    cat_feature_indices,
)
from src.data.dataset import ItemIdMap
from src.semantic_ids.prefix_tokens import (
    OOV_INDEX,
    build_prefix_vocab,
    save_vocab,
)
from src.semantic_stats.compatibility import build_compatibility_table


def _make_item_id_map(n_items: int = 8) -> ItemIdMap:
    return ItemIdMap(dense_to_raw=np.arange(n_items, dtype=np.int64))


def _write_empty_train_parquet(tmp_path: Path) -> Path:
    rows = [{"uid": 999, "item_id": 0, "timestamp": 0}]
    df = pl.DataFrame(rows)
    out = tmp_path / "train.parquet"
    df.write_parquet(out)
    return out


def _build_compat_npz(tmp_path: Path) -> Path:
    """Tiny self-consistent compat (du=1, di=1) reused from test_compat_features."""
    run_dir = tmp_path / "compat_run"
    run_dir.mkdir(exist_ok=True)
    user_codes = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int64)
    item_codes = np.array(
        [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1], [2, 0, 0], [2, 0, 1], [0, 1, 0], [1, 1, 0]],
        dtype=np.int64,
    )
    M = sp.csr_matrix(
        np.array(
            [[5, 4, 1, 1, 0, 0, 3, 1],
             [4, 5, 1, 0, 0, 0, 2, 2],
             [0, 0, 3, 4, 2, 1, 0, 1],
             [0, 1, 4, 3, 1, 2, 0, 1]],
            dtype=np.float64,
        )
    )
    table = build_compatibility_table(user_codes, item_codes, M, du=1, di=1, alpha=1.0)
    np.savez_compressed(run_dir / "compat_u1_i1.npz", **table.to_npz_dict())
    return run_dir


def _build_prefix_vocab_and_item_codes(tmp_path: Path) -> tuple[Path, Path, np.ndarray, np.ndarray]:
    """Set up tmp prefix_vocab + item_codes layout matching production paths."""
    user_codes = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int64)
    item_codes = np.array(
        [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1], [2, 0, 0], [2, 0, 1], [0, 1, 0], [1, 1, 0]],
        dtype=np.int64,
    )
    user_vocab = build_prefix_vocab(user_codes, source="t_user")
    item_vocab = build_prefix_vocab(item_codes, source="t_item")
    vocab_dir = tmp_path / "artifacts" / "prefix_vocab" / "seedX"
    vocab_dir.mkdir(parents=True)
    save_vocab(user_vocab, vocab_dir / "user_vocab.json")
    save_vocab(item_vocab, vocab_dir / "item_vocab.json")
    item_codes_dir = tmp_path / "artifacts" / "item_codes" / "items_seedX"
    item_codes_dir.mkdir(parents=True)
    np.save(item_codes_dir / "item_codes.npy", item_codes)
    return vocab_dir, item_codes_dir, user_codes, item_codes


@pytest.fixture
def prefix_setup(tmp_path: Path, monkeypatch):
    train_parquet = _write_empty_train_parquet(tmp_path)
    compat_run_dir = _build_compat_npz(tmp_path)
    vocab_dir, item_codes_dir, user_codes, item_codes = (
        _build_prefix_vocab_and_item_codes(tmp_path)
    )
    item_id_map = _make_item_id_map(n_items=8)
    all_uids = np.arange(4, dtype=np.int64)

    from src.catboost_ranker import interactions as inter_mod
    monkeypatch.setattr(inter_mod, "REPO_ROOT", tmp_path)
    (tmp_path / "artifacts" / "compatibility").mkdir(parents=True, exist_ok=True)
    target = tmp_path / "artifacts" / "compatibility" / "compat_run"
    if target.exists():
        for f in target.glob("*"):
            f.unlink()
        target.rmdir()
    target.symlink_to(compat_run_dir)
    return {
        "train_parquet": train_parquet,
        "user_codes": user_codes,
        "item_codes": item_codes,
        "all_uids": all_uids,
        "item_id_map": item_id_map,
        "vocab_dir_run": "seedX",
        "item_codes_run": "items_seedX",
    }


def _make_cfg(prefix_setup: dict) -> InteractionConfig:
    return InteractionConfig(
        seed=42,
        sasrec_content_run="dummy",
        audio_centroid_run="dummy",
        rqvae_run="dummy",
        codemf_run="dummy",
        hskmeans_run="dummy",
        permute_features=False,
        compat_run="compat_run",
        prefix_vocab_run=prefix_setup["vocab_dir_run"],
        item_codes_run=prefix_setup["item_codes_run"],
    )


def _make_builder(prefix_setup: dict, active_features: tuple[str, ...]) -> InteractionFeatureBuilder:
    return InteractionFeatureBuilder(
        cfg=_make_cfg(prefix_setup),
        active_features=active_features,
        all_uids=prefix_setup["all_uids"],
        user_codes_rqvae=np.zeros_like(prefix_setup["user_codes"]),
        user_codes_hsk=prefix_setup["user_codes"],
        item_id_map=prefix_setup["item_id_map"],
        train_parquet=prefix_setup["train_parquet"],
        permute_seed=42,
    )


def test_prefix_user_feature_returns_encoded_id(prefix_setup) -> None:
    builder = _make_builder(prefix_setup, ("prefix_user_L1",))
    u = np.array([0, 1, 2, 3], dtype=np.int64)
    i = np.array([0, 0, 0, 0], dtype=np.int64)
    out = builder.compute_for_pairs(u, i)
    assert out.shape == (4, 1)
    assert out[:, 0].tolist() == [1.0, 1.0, 2.0, 2.0]


def test_prefix_item_feature_returns_encoded_id(prefix_setup) -> None:
    builder = _make_builder(prefix_setup, ("prefix_item_L1",))
    u = np.array([0, 0, 0, 0], dtype=np.int64)
    i = np.array([0, 1, 2, 4], dtype=np.int64)
    out = builder.compute_for_pairs(u, i)
    assert out[:, 0].tolist() == [1.0, 1.0, 2.0, 3.0]


def test_prefix_block_matches_pairs(prefix_setup) -> None:
    builder = _make_builder(prefix_setup, ("prefix_user_L2", "prefix_item_L2"))
    u = np.array([0, 1, 2, 3], dtype=np.int64)
    block = builder.compute_for_user_block(u)
    for ub_idx, u_row in enumerate(u.tolist()):
        i_arr = np.arange(8, dtype=np.int64)
        per_item = builder.compute_for_pairs(np.full_like(i_arr, u_row), i_arr)
        np.testing.assert_array_equal(block[ub_idx], per_item)


def test_oov_codes_map_to_zero(prefix_setup, tmp_path: Path) -> None:
    """If user codes contain a value not in vocab, encoding returns OOV_INDEX."""
    user_codes = prefix_setup["user_codes"].copy()
    user_codes[3, 0] = 9
    builder = InteractionFeatureBuilder(
        cfg=_make_cfg(prefix_setup),
        active_features=("prefix_user_L1",),
        all_uids=prefix_setup["all_uids"],
        user_codes_rqvae=np.zeros_like(user_codes),
        user_codes_hsk=user_codes,
        item_id_map=prefix_setup["item_id_map"],
        train_parquet=prefix_setup["train_parquet"],
        permute_seed=42,
    )
    u = np.array([0, 3], dtype=np.int64)
    i = np.array([0, 0], dtype=np.int64)
    out = builder.compute_for_pairs(u, i)
    assert out[0, 0] == 1.0
    assert out[1, 0] == float(OOV_INDEX)


def test_cat_feature_indices_helper() -> None:
    active = ("compat_u3_i3", "prefix_user_L1", "compat_u2_i3", "prefix_item_L2")
    idx = cat_feature_indices(active)
    assert idx == [1, 3]
    assert {active[i] for i in idx} <= CATEGORICAL_FEATURES


def test_assertion_when_prefix_active_without_vocab_run(prefix_setup) -> None:
    """Missing prefix_vocab_run must raise during builder __init__."""
    cfg = InteractionConfig(
        seed=42,
        sasrec_content_run="dummy",
        audio_centroid_run="dummy",
        rqvae_run="dummy",
        codemf_run="dummy",
        hskmeans_run="dummy",
        compat_run="compat_run",
        prefix_vocab_run=None,
        item_codes_run=prefix_setup["item_codes_run"],
    )
    with pytest.raises(AssertionError, match="prefix_vocab_run"):
        InteractionFeatureBuilder(
            cfg=cfg,
            active_features=("prefix_user_L1",),
            all_uids=prefix_setup["all_uids"],
            user_codes_rqvae=np.zeros_like(prefix_setup["user_codes"]),
            user_codes_hsk=prefix_setup["user_codes"],
            item_id_map=prefix_setup["item_id_map"],
            train_parquet=prefix_setup["train_parquet"],
            permute_seed=42,
        )
