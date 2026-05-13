from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from src.catboost_ranker.interactions import (
    PRESETS,
    InteractionConfig,
    InteractionFeatureBuilder,
    _parse_compat_feature_name,
)
from src.data.dataset import ItemIdMap
from src.semantic_stats.compatibility import build_compatibility_table


def _make_item_id_map(n_items: int = 8) -> ItemIdMap:
    return ItemIdMap(dense_to_raw=np.arange(n_items, dtype=np.int64))


def _write_empty_train_parquet(tmp_path: Path) -> Path:
    """Train parquet with one row under an out-of-cohort uid so all test users"""
    rows = [{"uid": 999, "item_id": 0, "timestamp": 0}]
    df = pl.DataFrame(rows)
    out = tmp_path / "train.parquet"
    df.write_parquet(out)
    return out


def _build_consistent_compat_npz(tmp_path: Path, *, du: int = 1, di: int = 1) -> tuple[Path, np.ndarray]:
    """Write a self-consistent ``compat_u{du}_i{di}.npz`` and return ``(run_dir, compat)``."""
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
    table = build_compatibility_table(user_codes, item_codes, M, du=du, di=di, alpha=1.0)
    np.savez_compressed(run_dir / f"compat_u{du}_i{di}.npz", **table.to_npz_dict())
    return run_dir, table.compat


@pytest.fixture
def compat_setup(tmp_path: Path, monkeypatch):
    n_users = 4
    n_items = 8
    train_parquet = _write_empty_train_parquet(tmp_path)
    compat_run_dir, compat_matrix = _build_consistent_compat_npz(tmp_path, du=1, di=1)
    item_id_map = _make_item_id_map(n_items=n_items)
    user_codes_hsk = np.array(
        [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]],
        dtype=np.int64,
    )
    user_codes_rqvae = np.zeros_like(user_codes_hsk)
    all_uids = np.arange(n_users, dtype=np.int64)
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
        "user_codes_hsk": user_codes_hsk,
        "user_codes_rqvae": user_codes_rqvae,
        "all_uids": all_uids,
        "item_id_map": item_id_map,
        "compat_matrix": compat_matrix,
    }


def _make_cfg(compat_run: str = "compat_run", **overrides) -> InteractionConfig:
    base = dict(
        seed=42,
        sasrec_content_run="dummy",
        audio_centroid_run="dummy",
        rqvae_run="dummy",
        codemf_run="dummy",
        hskmeans_run="dummy",
        compat_run=compat_run,
    )
    base.update(overrides)
    return InteractionConfig(**base)


def test_load_user_codes_for_all_train_priority(tmp_path: Path) -> None:
    """Regression test for split-priority bug found in 2026-05-08 third-pass review."""
    from src.catboost_ranker.interactions import load_user_codes_for_all

    np.save(tmp_path / "train_codes.npy", np.array([[1, 2], [3, 4]], dtype=np.int64))
    np.save(tmp_path / "train_user_ids.npy", np.array([100, 200], dtype=np.int64))
    np.save(tmp_path / "test_codes.npy", np.array([[9, 9]], dtype=np.int64))
    np.save(tmp_path / "test_user_ids.npy", np.array([100], dtype=np.int64))
    np.save(tmp_path / "val_codes.npy", np.zeros((0, 2), dtype=np.int64))
    np.save(tmp_path / "val_user_ids.npy", np.zeros((0,), dtype=np.int64))

    out = load_user_codes_for_all(tmp_path, np.array([100, 200], dtype=np.int64))
    np.testing.assert_array_equal(out[0], [1, 2])
    np.testing.assert_array_equal(out[1], [3, 4])


def test_load_user_codes_for_all_test_only_user_falls_back(tmp_path: Path) -> None:
    """Sanity: a user present only in test (not train/val) still gets their"""
    from src.catboost_ranker.interactions import load_user_codes_for_all

    np.save(tmp_path / "train_codes.npy", np.array([[1, 2]], dtype=np.int64))
    np.save(tmp_path / "train_user_ids.npy", np.array([100], dtype=np.int64))
    np.save(tmp_path / "test_codes.npy", np.array([[7, 8]], dtype=np.int64))
    np.save(tmp_path / "test_user_ids.npy", np.array([300], dtype=np.int64))
    np.save(tmp_path / "val_codes.npy", np.zeros((0, 2), dtype=np.int64))
    np.save(tmp_path / "val_user_ids.npy", np.zeros((0,), dtype=np.int64))

    out = load_user_codes_for_all(tmp_path, np.array([100, 300], dtype=np.int64))
    np.testing.assert_array_equal(out[0], [1, 2])
    np.testing.assert_array_equal(out[1], [7, 8])


def test_parse_compat_feature_name() -> None:
    assert _parse_compat_feature_name("compat_u1_i1") == (1, 1)
    assert _parse_compat_feature_name("compat_u3_i2") == (3, 2)
    assert _parse_compat_feature_name("compat_u2_i3") == (2, 3)
    with pytest.raises(AssertionError):
        _parse_compat_feature_name("hsk_prefix2_count")


def test_compat_real_per_pair_lookup(compat_setup) -> None:
    s = compat_setup
    compat_matrix = s["compat_matrix"]
    builder = InteractionFeatureBuilder(
        cfg=_make_cfg(),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    u = np.array([0, 0, 0], dtype=np.int64)
    i = np.array([0, 2, 4], dtype=np.int64)
    out = builder.compute_for_pairs(u, i)
    np.testing.assert_allclose(out[:, 0], compat_matrix[0, [0, 1, 2]], atol=1e-6)
    u2 = np.array([2, 2, 2], dtype=np.int64)
    i2 = np.array([0, 2, 4], dtype=np.int64)
    out2 = builder.compute_for_pairs(u2, i2)
    np.testing.assert_allclose(out2[:, 0], compat_matrix[1, [0, 1, 2]], atol=1e-6)


def test_compat_real_block_matches_per_pair(compat_setup) -> None:
    s = compat_setup
    builder = InteractionFeatureBuilder(
        cfg=_make_cfg(),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    u = np.array([0, 1, 2, 3], dtype=np.int64)
    block = builder.compute_for_user_block(u)
    assert block.shape == (4, 8, 1)
    for u_row in range(4):
        per_item = builder.compute_for_pairs(
            np.full(8, u_row, dtype=np.int64),
            np.arange(8, dtype=np.int64),
        )
        np.testing.assert_allclose(block[u_row, :, 0], per_item[:, 0], atol=1e-6)


def test_compat_permute_user_changes_assignment(compat_setup) -> None:
    s = compat_setup
    real = InteractionFeatureBuilder(
        cfg=_make_cfg(),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    permuted = InteractionFeatureBuilder(
        cfg=_make_cfg(compat_permute_user=True),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    real_groups = real._compat_packs[(1, 1)].user_group_per_row
    perm_groups = permuted._compat_packs[(1, 1)].user_group_per_row
    assert not np.array_equal(real_groups, perm_groups), (
        "permute_user should produce a different user→group assignment"
    )
    np.testing.assert_array_equal(np.sort(real_groups), np.sort(perm_groups))
    real_pack_groups = real._compat_packs[(1, 1)].real_user_group_per_row
    perm_real_groups = permuted._compat_packs[(1, 1)].real_user_group_per_row
    np.testing.assert_array_equal(real_groups, real_pack_groups)
    np.testing.assert_array_equal(real_groups, perm_real_groups)
    assert (perm_groups != perm_real_groups).sum() > 0, (
        "permute_user must produce mismatch rows for LOO masking"
    )


def test_compat_prefix_permuted_user_records_real_groups(compat_setup) -> None:
    """Regression test for the prefix_permuted_user catboost path bug"""
    s = compat_setup
    n_users = 4
    real = InteractionFeatureBuilder(
        cfg=_make_cfg(),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    prefix_permuted = InteractionFeatureBuilder(
        cfg=_make_cfg(permute_features=True),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    real_pack = real._compat_packs[(1, 1)]
    perm_pack = prefix_permuted._compat_packs[(1, 1)]
    np.testing.assert_array_equal(
        real_pack.user_group_per_row, real_pack.real_user_group_per_row
    )
    np.testing.assert_array_equal(
        perm_pack.real_user_group_per_row, real_pack.real_user_group_per_row
    )
    moved = (perm_pack.user_group_per_row != perm_pack.real_user_group_per_row).sum()
    assert moved >= 1, (
        f"prefix_permuted_user must move ≥1 user to a different lookup group, got {moved}"
    )
    from src.semantic_stats.compatibility import loo_safe_user_listens
    fake_listens = np.ones(n_users, dtype=np.float64)
    masked = loo_safe_user_listens(
        perm_pack.user_group_per_row,
        perm_pack.real_user_group_per_row,
        fake_listens,
    )
    np.testing.assert_array_equal(
        masked == 0,
        perm_pack.user_group_per_row != perm_pack.real_user_group_per_row,
    )


def test_compat_permute_item_changes_assignment(compat_setup) -> None:
    s = compat_setup
    real = InteractionFeatureBuilder(
        cfg=_make_cfg(),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    permuted = InteractionFeatureBuilder(
        cfg=_make_cfg(compat_permute_item=True),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    real_h = real._compat_packs[(1, 1)].item_group_per_item
    perm_h = permuted._compat_packs[(1, 1)].item_group_per_item
    assert not np.array_equal(real_h, perm_h)
    np.testing.assert_array_equal(np.sort(real_h), np.sort(perm_h))


def test_compat_random_hash_item_uses_full_vocab(compat_setup) -> None:
    s = compat_setup
    builder = InteractionFeatureBuilder(
        cfg=_make_cfg(compat_random_hash_item=True),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    rh_h = builder._compat_packs[(1, 1)].item_group_per_item
    assert int(rh_h.min()) >= 0
    assert int(rh_h.max()) < 3


def test_compat_random_hash_user_uses_full_vocab(compat_setup) -> None:
    """Symmetric H3 mirror — random_hash on user side, full bit budget."""
    s = compat_setup
    builder = InteractionFeatureBuilder(
        cfg=_make_cfg(compat_random_hash_user=True),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    rh_g = builder._compat_packs[(1, 1)].user_group_per_row
    assert int(rh_g.min()) >= 0
    assert int(rh_g.max()) < 2
    assert (rh_g >= 0).all()


def test_four_compat_controls_are_mutually_exclusive() -> None:
    """All four compat-side controls are pairwise mutually exclusive."""
    pairs = [
        {"compat_permute_user": True, "compat_permute_item": True},
        {"compat_permute_user": True, "compat_random_hash_item": True},
        {"compat_permute_user": True, "compat_random_hash_user": True},
        {"compat_permute_item": True, "compat_random_hash_item": True},
        {"compat_permute_item": True, "compat_random_hash_user": True},
        {"compat_random_hash_item": True, "compat_random_hash_user": True},
    ]
    for kw in pairs:
        with pytest.raises(ValueError, match="mutually exclusive"):
            InteractionConfig(
                seed=42,
                sasrec_content_run="dummy",
                audio_centroid_run="dummy",
                rqvae_run="dummy",
                codemf_run="dummy",
                hskmeans_run="dummy",
                compat_run="x",
                **kw,
            )


def test_presets_compat_strong_and_full_have_correct_features() -> None:
    assert PRESETS["compat_strong"] == ("compat_u3_i3", "compat_u2_i3", "compat_u3_i2")
    assert len(PRESETS["compat_full"]) == 9
    for f in PRESETS["compat_full"]:
        assert f.startswith("compat_u")
    assert "compat_u3_i3" in PRESETS["all_semantic_compat"]
