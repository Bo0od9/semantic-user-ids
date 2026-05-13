from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from src.catboost_ranker.interactions import InteractionConfig, InteractionFeatureBuilder
from src.data.dataset import ItemIdMap
from src.semantic_stats.compatibility import (
    apply_loo_to_block,
    apply_loo_to_user_row,
    build_compatibility_table,
    smoothed_loo_lift_block,
)


def _make_item_id_map(n_items: int = 8) -> ItemIdMap:
    return ItemIdMap(dense_to_raw=np.arange(n_items, dtype=np.int64))


@pytest.fixture
def loo_setup(tmp_path: Path, monkeypatch):
    """Fixture with non-zero train listens, so LOO has something to subtract."""
    n_users, n_items = 4, 8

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

    run_dir = tmp_path / "compat_run"
    run_dir.mkdir()
    np.savez_compressed(run_dir / "compat_u1_i1.npz", **table.to_npz_dict())

    rows: list[dict[str, int]] = []
    coo = M.tocoo()
    for u, i, c in zip(coo.row, coo.col, coo.data):
        for k in range(int(c)):
            rows.append({"uid": int(u), "item_id": int(i), "timestamp": int(u * 100 + i * 10 + k)})
    parquet = tmp_path / "train.parquet"
    pl.DataFrame(rows).write_parquet(parquet)

    from src.catboost_ranker import interactions as inter_mod
    monkeypatch.setattr(inter_mod, "REPO_ROOT", tmp_path)
    (tmp_path / "artifacts" / "compatibility").mkdir(parents=True, exist_ok=True)
    target = tmp_path / "artifacts" / "compatibility" / "compat_run"
    if target.exists():
        for f in target.glob("*"):
            f.unlink()
        target.rmdir()
    target.symlink_to(run_dir)

    return {
        "all_uids": np.arange(n_users, dtype=np.int64),
        "item_id_map": _make_item_id_map(n_items=n_items),
        "user_codes_hsk": user_codes,
        "user_codes_rqvae": np.zeros_like(user_codes),
        "train_parquet": parquet,
        "table": table,
        "M": M,
    }


def _make_cfg(**overrides) -> InteractionConfig:
    base = dict(
        seed=42,
        sasrec_content_run="dummy",
        audio_centroid_run="dummy",
        rqvae_run="dummy",
        codemf_run="dummy",
        hskmeans_run="dummy",
        compat_run="compat_run",
    )
    base.update(overrides)
    return InteractionConfig(**base)


def test_compat_pack_loads_count_fields(loo_setup):
    s = loo_setup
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
    pack = builder._compat_packs[(1, 1)]
    np.testing.assert_allclose(pack.count_gh, s["table"].count_gh)
    np.testing.assert_allclose(pack.count_g, s["table"].count_g)
    np.testing.assert_allclose(pack.count_h, s["table"].count_h)
    assert pack.alpha == s["table"].alpha
    assert pack.n_total == s["table"].n_total
    item_group_idx = s["table"].item_group_idx
    n_item_groups = int(s["table"].count_h.shape[0])
    S = sp.csr_matrix(
        (np.ones(s["item_id_map"].n_items), (np.arange(s["item_id_map"].n_items), item_group_idx)),
        shape=(s["item_id_map"].n_items, n_item_groups),
    )
    expected = np.asarray((s["M"] @ S).todense(), dtype=np.float64)
    np.testing.assert_allclose(pack.user_listens_per_item_group, expected)


def test_compat_loo_matches_apply_loo_to_user_row(loo_setup):
    """``compute_for_pairs`` per-pair output equals ``apply_loo_to_user_row`` indexed by h."""
    s = loo_setup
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
    pack = builder._compat_packs[(1, 1)]
    table = s["table"]
    for u in range(4):
        loo_row = apply_loo_to_user_row(table, u, pack.user_listens_per_item_group[u])
        i_arr = np.arange(8, dtype=np.int64)
        u_arr = np.full(8, u, dtype=np.int64)
        pair_out = builder.compute_for_pairs(u_arr, i_arr)[:, 0]
        expected = loo_row[pack.item_group_per_item]
        np.testing.assert_allclose(pair_out, expected, atol=1e-6)


def test_compat_loo_block_matches_per_pair(loo_setup):
    s = loo_setup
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
    block = builder.compute_for_user_block(np.arange(4, dtype=np.int64))
    assert block.shape == (4, 8, 1)
    for u in range(4):
        per_pair = builder.compute_for_pairs(
            np.full(8, u, dtype=np.int64), np.arange(8, dtype=np.int64)
        )
        np.testing.assert_allclose(block[u, :, 0], per_pair[:, 0], atol=1e-6)


def test_compat_loo_changes_value_vs_saved(loo_setup):
    """LOO with non-zero listens must differ from the saved (full-train) compat."""
    s = loo_setup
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
    pack = builder._compat_packs[(1, 1)]
    saved = float(pack.compat[pack.user_group_per_row[0], pack.item_group_per_item[0]])
    out = builder.compute_for_pairs(np.array([0]), np.array([0]))[0, 0]
    assert abs(out - saved) > 1e-3, (
        f"LOO output {out} should differ from saved compat {saved} "
        f"because user 0 has 5 listens on item 0"
    )


def test_sasrec_score_branch_matches_einsum(loo_setup, tmp_path, monkeypatch):
    """Block D D1: sasrec_score feature == einsum(z_user, item_matrix) raw inner-product."""
    s = loo_setup
    n_users = s["all_uids"].shape[0]
    n_items = s["item_id_map"].n_items
    rng = np.random.default_rng(123)
    z_users = rng.standard_normal((n_users, 8)).astype(np.float32)
    item_matrix = rng.standard_normal((n_items, 8)).astype(np.float32)
    sasrec_dir = tmp_path / "artifacts" / "user_vectors" / "sasrec_id_seed42"
    sasrec_dir.mkdir(parents=True, exist_ok=True)
    np.save(sasrec_dir / "item_matrix.npy", item_matrix)
    for split in ("train", "val", "test"):
        np.save(sasrec_dir / f"{split}_vecs.npy", z_users)
        np.save(sasrec_dir / f"{split}_user_ids.npy", s["all_uids"])

    from src.catboost_ranker import sasrec_scores as sasrec_mod
    monkeypatch.setattr(sasrec_mod, "REPO_ROOT", tmp_path)

    rng2 = np.random.default_rng(0)
    u_arr = rng2.integers(0, n_users, size=20, dtype=np.int64)
    i_arr = rng2.integers(0, n_items, size=20, dtype=np.int64)
    expected = np.einsum("bd,bd->b", z_users[u_arr], item_matrix[i_arr]).astype(np.float32)

    cfg_split = _make_cfg(sasrec_id_run="sasrec_id_seed42")
    builder_split = InteractionFeatureBuilder(
        cfg=cfg_split,
        active_features=("sasrec_score",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    out_split = builder_split.compute_for_pairs(u_arr, i_arr, split="train")
    np.testing.assert_allclose(out_split[:, 0], expected, atol=1e-5)

    with pytest.raises(RuntimeError, match="'split' kwarg is required"):
        builder_split.compute_for_pairs(u_arr, i_arr)

    cfg_legacy = _make_cfg(
        sasrec_id_run="sasrec_id_seed42",
        sasrec_score_state_source="legacy_first_available",
    )
    builder_legacy = InteractionFeatureBuilder(
        cfg=cfg_legacy,
        active_features=("sasrec_score",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    out_legacy = builder_legacy.compute_for_pairs(u_arr, i_arr)
    np.testing.assert_allclose(out_legacy[:, 0], expected, atol=1e-5)


def test_a2_listens_concat_train_val(loo_setup, tmp_path):
    """Block D D2: ``use_a2_listens=True`` extends per-user listens with val parquet."""
    s = loo_setup
    val_rows = [
        {"uid": 0, "item_id": 0, "timestamp": 9_000_001},
        {"uid": 0, "item_id": 0, "timestamp": 9_000_002},
        {"uid": 2, "item_id": 4, "timestamp": 9_000_003},
    ]
    val_parquet = tmp_path / "val.parquet"
    pl.DataFrame(val_rows).write_parquet(val_parquet)

    builder_train_only = InteractionFeatureBuilder(
        cfg=_make_cfg(),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
    )
    listens_train_only = builder_train_only._user_listens_count.toarray()

    builder_a2 = InteractionFeatureBuilder(
        cfg=_make_cfg(use_a2_listens=True),
        active_features=("compat_u1_i1",),
        all_uids=s["all_uids"],
        user_codes_rqvae=s["user_codes_rqvae"],
        user_codes_hsk=s["user_codes_hsk"],
        item_id_map=s["item_id_map"],
        train_parquet=s["train_parquet"],
        permute_seed=42,
        val_parquet=val_parquet,
    )
    listens_a2 = builder_a2._user_listens_count.toarray()

    expected_diff = np.zeros_like(listens_train_only)
    expected_diff[0, 0] = 2
    expected_diff[2, 4] = 1
    np.testing.assert_array_equal(listens_a2 - listens_train_only, expected_diff)


def test_a2_listens_requires_val_parquet(loo_setup):
    """Block D D2: setting ``use_a2_listens=True`` without ``val_parquet`` raises."""
    s = loo_setup
    with pytest.raises(ValueError, match="val_parquet"):
        InteractionFeatureBuilder(
            cfg=_make_cfg(use_a2_listens=True),
            active_features=("compat_u1_i1",),
            all_uids=s["all_uids"],
            user_codes_rqvae=s["user_codes_rqvae"],
            user_codes_hsk=s["user_codes_hsk"],
            item_id_map=s["item_id_map"],
            train_parquet=s["train_parquet"],
            permute_seed=42,
        )


def test_apply_loo_to_block_matches_user_row():
    """The block API matches the per-row API on a randomised input."""
    rng = np.random.default_rng(0)
    n_user_groups, n_item_groups, n_users = 5, 7, 11
    user_group_idx = rng.integers(0, n_user_groups, size=n_users).astype(np.int64)
    count_gh = rng.uniform(0.0, 100.0, size=(n_user_groups, n_item_groups))
    count_g = count_gh.sum(axis=1)
    count_h = count_gh.sum(axis=0)
    n_total = float(count_gh.sum())
    listens = rng.uniform(0.0, 5.0, size=(n_users, n_item_groups))

    from src.semantic_stats.compatibility import CompatibilityTable

    table = CompatibilityTable(
        compat=np.zeros_like(count_gh, dtype=np.float32),
        count_gh=count_gh,
        count_g=count_g,
        count_h=count_h,
        n_total=n_total,
        user_group_keys=np.zeros((n_user_groups, 1), dtype=np.int64),
        item_group_keys=np.zeros((n_item_groups, 1), dtype=np.int64),
        user_group_idx=user_group_idx,
        item_group_idx=np.zeros(1, dtype=np.int64),
        du=1,
        di=1,
        alpha=1.0,
    )
    block = apply_loo_to_block(table, np.arange(n_users), listens)
    rowwise = np.stack(
        [apply_loo_to_user_row(table, u, listens[u]) for u in range(n_users)],
        axis=0,
    )
    np.testing.assert_allclose(block, rowwise, atol=1e-9)


def test_compat_loo_singleton_fallback_finite():
    """If LOO drives ``count_g - sum(listens)`` to ≤ 0, the output stays finite."""
    user_listens = np.array([10.0, 5.0])
    g_block = np.array([0])
    count_gh = np.array([[10.0, 5.0]])
    count_g = np.array([15.0])
    count_h = np.array([10.0, 5.0])
    n_total = 15.0
    out = smoothed_loo_lift_block(
        g_block=g_block,
        count_gh=count_gh,
        count_g=count_g,
        count_h=count_h,
        n_total=n_total,
        alpha=1.0,
        user_listens_block=user_listens[None, :],
    )
    assert np.all(np.isfinite(out)), f"LOO singleton fallback must stay finite: got {out}"
