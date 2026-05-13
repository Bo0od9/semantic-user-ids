from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest
import scipy.sparse as sp

from src.retrieval.compat_candidates import (
    CompatPack,
    apply_in_memory_controls,
    compat_score_per_item_block,
    gen_compat_prefix_pop,
    load_compat_pack,
)
from src.semantic_stats.compatibility import (
    build_compatibility_table,
    smoothed_loo_lift_block,
)


def _make_synth_pack(seed: int = 0, with_listens: bool = True) -> CompatPack:
    """Build a small CompatPack from synthetic codes + interactions."""
    rng = np.random.default_rng(seed)
    n_users = 8
    n_items = 12
    user_codes = np.column_stack([
        np.array([0, 0, 0, 0, 1, 1, 1, 1]),
        np.array([0, 0, 1, 1, 0, 0, 1, 1]),
    ])
    item_codes = np.column_stack([
        rng.integers(0, 2, size=n_items),
        rng.integers(0, 2, size=n_items),
    ])
    rows = []
    cols = []
    vals = []
    for u in range(n_users):
        items = rng.choice(n_items, size=5, replace=False)
        for it in items:
            rows.append(u)
            cols.append(it)
            vals.append(rng.integers(1, 4))
    M = sp.csr_matrix(
        (np.asarray(vals), (np.asarray(rows), np.asarray(cols))),
        shape=(n_users, n_items),
    )
    table = build_compatibility_table(user_codes, item_codes, M, du=2, di=2, alpha=1.0)
    tmp = REPO_ROOT / "tests" / "_tmp_compat"
    tmp.mkdir(exist_ok=True)
    npz = tmp / "compat_u2_i2.npz"
    np.savez(npz, **table.to_npz_dict())
    pack = load_compat_pack(
        compat_dir=tmp,
        du=2,
        di=2,
        user_codes_hsk=user_codes,
        user_listens_csr=M if with_listens else None,
        n_items=n_items,
    )
    return pack


def test_compat_pack_loads_sprint1_real_seed42():
    """Smoke-test against the real Sprint 1 artefact for seed 42."""
    compat_dir = REPO_ROOT / "artifacts" / "compatibility" / "hsk_user_x_hsk_item_seed42"
    if not compat_dir.exists():
        pytest.skip("Sprint 1 compat artefacts not present")
    user_codes_dir = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes" / "hskmeans_B16-8-8_m5_seed42"
    if not user_codes_dir.exists():
        pytest.skip("HSK user codes not present")
    train_codes = np.load(user_codes_dir / "train_codes.npy").astype(np.int64)
    n_train = train_codes.shape[0]
    pack = load_compat_pack(
        compat_dir=compat_dir,
        du=3,
        di=3,
        user_codes_hsk=train_codes,
        user_listens_csr=None,
        n_items=260927,
    )
    assert pack.compat.shape == (575, 1016), pack.compat.shape
    assert pack.alpha == 1.0
    assert pack.du == 3 and pack.di == 3
    assert pack.user_group_per_row.shape == (n_train,)
    assert pack.item_group_per_item.shape == (260927,)
    assert (pack.user_group_per_row >= 0).all()


def test_compat_score_per_item_zero_listens_matches_saved_row():
    """For users with zero train history, LOO is a no-op."""
    pack = _make_synth_pack(seed=0, with_listens=False)
    n_users = pack.user_group_per_row.shape[0]
    user_rows = np.arange(n_users, dtype=np.int64)
    block = compat_score_per_item_block(pack, user_rows)
    for u in range(n_users):
        g = int(pack.user_group_per_row[u])
        assert g >= 0
        expected = pack.compat[g][pack.item_group_per_item]
        np.testing.assert_allclose(block[u], expected, atol=1e-5)


def test_compat_score_per_item_with_listens_differs_from_no_loo():
    """LOO subtract must produce different scores than the saved compat row"""
    pack = _make_synth_pack(seed=1, with_listens=True)
    n_users = pack.user_group_per_row.shape[0]
    user_rows = np.arange(n_users, dtype=np.int64)
    block_loo = compat_score_per_item_block(pack, user_rows)
    saved = pack.compat[pack.user_group_per_row[user_rows]][:, pack.item_group_per_item]
    diff = np.abs(block_loo - saved).max()
    assert diff > 1e-6, (
        f"LOO subtract had no effect (diff={diff}); listens were probably "
        "too small relative to total — pick another seed in the test."
    )


def test_gen_compat_prefix_pop_returns_M_unique_per_user():
    pack = _make_synth_pack(seed=2)
    n_users = pack.user_group_per_row.shape[0]
    n_items = pack.item_group_per_item.shape[0]
    distinct_pop = np.arange(n_items, 0, -1, dtype=np.int64)
    fallback_top = np.argsort(-distinct_pop, kind="stable").astype(np.int64)
    M = 5
    cands = gen_compat_prefix_pop(
        pack=pack,
        query_user_rows=np.arange(n_users, dtype=np.int64),
        distinct_pop=distinct_pop,
        M=M,
        fallback_top=fallback_top[:M],
        n_items=n_items,
    )
    assert cands.shape == (n_users, M)
    for u in range(n_users):
        assert len(set(cands[u].tolist())) == M, f"row {u} has dups: {cands[u]}"


def test_gen_compat_prefix_pop_pad_when_no_prefix_match():
    """Users with -1 user_group fall back entirely to global pop."""
    pack = _make_synth_pack(seed=3)
    pack.user_group_per_row[0] = -1
    n_items = pack.item_group_per_item.shape[0]
    distinct_pop = np.arange(n_items, 0, -1, dtype=np.int64)
    fallback_top = np.argsort(-distinct_pop, kind="stable").astype(np.int64)
    M = 5
    cands = gen_compat_prefix_pop(
        pack=pack,
        query_user_rows=np.arange(pack.user_group_per_row.shape[0], dtype=np.int64),
        distinct_pop=distinct_pop,
        M=M,
        fallback_top=fallback_top[:M],
        n_items=n_items,
    )
    np.testing.assert_array_equal(cands[0], fallback_top[:M])


def test_apply_in_memory_controls_real_returns_same_pack():
    pack = _make_synth_pack(seed=4)
    pack2 = apply_in_memory_controls(pack, "real", seed=42)
    assert pack2 is pack


def test_apply_in_memory_controls_permuted_user_changes_lookup_only():
    pack = _make_synth_pack(seed=5)
    pack2 = apply_in_memory_controls(pack, "permuted_user", seed=42)
    np.testing.assert_array_equal(pack.compat, pack2.compat)
    np.testing.assert_array_equal(pack.item_group_per_item, pack2.item_group_per_item)
    if (pack.user_group_per_row != pack2.user_group_per_row).any():
        assert sorted(pack.user_group_per_row.tolist()) == sorted(
            pack2.user_group_per_row.tolist()
        ), "permutation must preserve marginal distribution of user groups"


def test_apply_in_memory_controls_random_hash_item_uniformly_remaps():
    pack = _make_synth_pack(seed=6)
    pack2 = apply_in_memory_controls(pack, "random_hash_item", seed=42)
    np.testing.assert_array_equal(pack.compat, pack2.compat)
    assert (pack2.item_group_per_item >= 0).all()
    assert (pack2.item_group_per_item < pack.n_item_groups).all()


def test_apply_in_memory_controls_random_hash_user_uniformly_remaps():
    pack = _make_synth_pack(seed=7)
    pack2 = apply_in_memory_controls(pack, "random_hash_user", seed=42)
    np.testing.assert_array_equal(pack.compat, pack2.compat)
    assert (pack2.user_group_per_row >= 0).all()
    assert (pack2.user_group_per_row < pack.n_user_groups).all()


def test_apply_in_memory_controls_unknown_mode_raises():
    pack = _make_synth_pack(seed=8)
    with pytest.raises(ValueError, match="unknown CompatControlMode"):
        apply_in_memory_controls(pack, "garbage_mode", seed=42)


def test_compat_score_per_item_zero_for_missing_prefix():
    pack = _make_synth_pack(seed=9)
    pack.user_group_per_row[0] = -1
    block = compat_score_per_item_block(pack, np.array([0, 1], dtype=np.int64))
    np.testing.assert_array_equal(block[0], np.zeros_like(block[0]))


def test_loo_block_consistency_with_smoothed_loo_lift_block():
    """compat_score_per_item_block must equal a manual call to"""
    pack = _make_synth_pack(seed=10, with_listens=True)
    user_rows = np.arange(pack.user_group_per_row.shape[0], dtype=np.int64)
    block = compat_score_per_item_block(pack, user_rows)
    g_block = pack.user_group_per_row[user_rows]
    valid = g_block >= 0
    expected = np.zeros_like(block)
    if valid.any():
        rows = smoothed_loo_lift_block(
            g_block=g_block[valid],
            count_gh=pack.count_gh,
            count_g=pack.count_g,
            count_h=pack.count_h,
            n_total=pack.n_total,
            alpha=pack.alpha,
            user_listens_block=pack.user_listens_per_item_group[user_rows[valid]],
        )
        expected[valid] = rows[:, pack.item_group_per_item]
    np.testing.assert_allclose(block, expected, atol=1e-6)




@pytest.mark.parametrize("mode", ["real", "permuted_user", "random_hash_user", "permuted_item", "random_hash_item"])
def test_apply_in_memory_controls_preserves_real_user_group_per_row(mode):
    """apply_in_memory_controls must carry real_user_group_per_row through"""
    pack = _make_synth_pack(seed=20, with_listens=True)
    real_g = pack.real_user_group_per_row.copy()
    np.testing.assert_array_equal(real_g, pack.user_group_per_row)
    out = apply_in_memory_controls(pack, mode=mode, seed=99)
    np.testing.assert_array_equal(out.real_user_group_per_row, real_g)
    if mode in {"permuted_user", "random_hash_user"}:
        assert (out.user_group_per_row != out.real_user_group_per_row).any(), (
            f"{mode} did not change any lookup group"
        )
    else:
        np.testing.assert_array_equal(out.user_group_per_row, out.real_user_group_per_row)


def test_compat_score_real_mode_matches_pre_fix_baseline():
    """Regression: under mode='real', loo_safe is a no-op so compat scores"""
    pack = _make_synth_pack(seed=30, with_listens=True)
    real_pack = apply_in_memory_controls(pack, mode="real", seed=0)
    user_rows = np.arange(real_pack.user_group_per_row.shape[0], dtype=np.int64)
    block = compat_score_per_item_block(real_pack, user_rows)
    g_block = real_pack.user_group_per_row[user_rows]
    valid = g_block >= 0
    expected = np.zeros_like(block)
    if valid.any():
        rows = smoothed_loo_lift_block(
            g_block=g_block[valid],
            count_gh=real_pack.count_gh,
            count_g=real_pack.count_g,
            count_h=real_pack.count_h,
            n_total=real_pack.n_total,
            alpha=real_pack.alpha,
            user_listens_block=real_pack.user_listens_per_item_group[user_rows[valid]],
        )
        expected[valid] = rows[:, real_pack.item_group_per_item]
    np.testing.assert_allclose(block, expected, atol=1e-6)


def test_compat_score_permuted_user_does_not_oversubtract():
    """Under permuted_user, lookup_g != real_g for ~all users → LOO must"""
    pack = _make_synth_pack(seed=40, with_listens=True)
    perm_pack = apply_in_memory_controls(pack, mode="permuted_user", seed=42)
    user_rows = np.arange(perm_pack.user_group_per_row.shape[0], dtype=np.int64)
    g_block = perm_pack.user_group_per_row[user_rows]
    valid = g_block >= 0
    if not valid.any():
        pytest.skip("no valid users in synthetic pack")
    from src.semantic_stats.compatibility import loo_safe_user_listens
    listens = loo_safe_user_listens(
        lookup_g=g_block[valid],
        real_g=perm_pack.real_user_group_per_row[user_rows[valid]],
        user_listens_block=perm_pack.user_listens_per_item_group[user_rows[valid]],
    )
    cg = perm_pack.count_g[g_block[valid]] - listens.sum(axis=1)
    assert (cg >= 0.0).all(), (
        f"After fix, cg should be non-negative for permuted_user; got min cg = {cg.min()}"
    )


def test_loo_safe_user_listens_zeros_mismatched_rows():
    from src.semantic_stats.compatibility import loo_safe_user_listens
    lookup = np.array([1, 2, 3, 1])
    real = np.array([1, 5, 6, 1])
    listens = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]])
    out = loo_safe_user_listens(lookup, real, listens)
    np.testing.assert_array_equal(out[0], [10.0, 20.0])
    np.testing.assert_array_equal(out[1], [0.0, 0.0])
    np.testing.assert_array_equal(out[2], [0.0, 0.0])
    np.testing.assert_array_equal(out[3], [70.0, 80.0])
    np.testing.assert_array_equal(listens[1], [30.0, 40.0])


def test_loo_safe_user_listens_noop_when_all_match():
    from src.semantic_stats.compatibility import loo_safe_user_listens
    lookup = np.array([1, 2, 3])
    listens = np.array([[10.0], [20.0], [30.0]])
    out = loo_safe_user_listens(lookup, lookup.copy(), listens)
    np.testing.assert_array_equal(out, listens)




def test_pad_to_M_excluding_skips_forbidden_in_fallback():
    """pad_to_M_excluding must drop forbidden ids regardless of whether they"""
    from src.retrieval.candidates_lib import pad_to_M_excluding

    primary = np.asarray([3, 4], dtype=np.int64)
    fallback = np.asarray([0, 1, 2, 5, 6], dtype=np.int64)
    forbidden = {0, 1}
    out = pad_to_M_excluding(primary, fallback, M=5, n_items=10, forbidden=forbidden)
    assert out.tolist() == [3, 4, 2, 5, 6]
    assert 0 not in out.tolist()
    assert 1 not in out.tolist()


def test_pad_to_M_excluding_raises_when_too_many_forbidden():
    from src.retrieval.candidates_lib import pad_to_M_excluding

    primary = np.empty(0, dtype=np.int64)
    fallback = np.asarray([0, 1, 2], dtype=np.int64)
    forbidden = set(range(3))
    with pytest.raises(ValueError, match="Could not produce 5 candidates"):
        pad_to_M_excluding(primary, fallback, M=5, n_items=3, forbidden=forbidden)


def _seen_csr_for_user(n_users: int, n_items: int, uid: int, items: list[int]):
    rows = np.full(len(items), uid, dtype=np.int64)
    cols = np.asarray(items, dtype=np.int64)
    data = np.ones(len(items), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))


def test_gen_compat_prefix_pop_exclude_seen_filters_fallback_items():
    """Regression: when exclude_seen=True and a seen item lives in"""
    pack = _make_synth_pack(seed=123, with_listens=True)
    n_users = pack.user_group_per_row.shape[0]
    n_items = pack.item_group_per_item.shape[0]

    distinct_pop = np.arange(n_items, 0, -1, dtype=np.int64)
    fallback_top = np.arange(n_items, dtype=np.int64)
    user_seen_csr = _seen_csr_for_user(n_users, n_items, uid=0, items=[0, 1])

    M = 5
    cands = gen_compat_prefix_pop(
        pack=pack,
        query_user_rows=np.array([0], dtype=np.int64),
        distinct_pop=distinct_pop,
        M=M,
        fallback_top=fallback_top,
        n_items=n_items,
        exclude_seen=True,
        user_seen_csr=user_seen_csr,
    )
    items_returned = set(cands[0].tolist())
    assert 0 not in items_returned, f"seen item 0 leaked through fallback: {cands[0]}"
    assert 1 not in items_returned, f"seen item 1 leaked through fallback: {cands[0]}"
    assert len(items_returned) == M, f"expected {M} unique candidates, got {cands[0]}"


def test_gen_compat_prefix_pop_missing_prefix_exclude_seen_filters_fallback():
    """Regression: missing-prefix branch (g < 0) must also honor exclude_seen"""
    pack = _make_synth_pack(seed=124, with_listens=True)
    n_users = pack.user_group_per_row.shape[0]
    n_items = pack.item_group_per_item.shape[0]

    pack.user_group_per_row[0] = -1

    distinct_pop = np.arange(n_items, 0, -1, dtype=np.int64)
    fallback_top = np.arange(n_items, dtype=np.int64)
    user_seen_csr = _seen_csr_for_user(n_users, n_items, uid=0, items=[0, 1])

    M = 5
    cands = gen_compat_prefix_pop(
        pack=pack,
        query_user_rows=np.array([0], dtype=np.int64),
        distinct_pop=distinct_pop,
        M=M,
        fallback_top=fallback_top,
        n_items=n_items,
        exclude_seen=True,
        user_seen_csr=user_seen_csr,
    )
    items_returned = set(cands[0].tolist())
    assert 0 not in items_returned, f"seen item 0 leaked in missing-prefix branch: {cands[0]}"
    assert 1 not in items_returned, f"seen item 1 leaked in missing-prefix branch: {cands[0]}"
    assert len(items_returned) == M


def test_gen_compat_prefix_pop_keep_seen_unchanged():
    """When exclude_seen=False, seen items must NOT be filtered (preserves"""
    pack = _make_synth_pack(seed=125, with_listens=True)
    n_items = pack.item_group_per_item.shape[0]
    distinct_pop = np.arange(n_items, 0, -1, dtype=np.int64)
    fallback_top = np.arange(n_items, dtype=np.int64)

    M = 5
    cands_no_csr = gen_compat_prefix_pop(
        pack=pack,
        query_user_rows=np.array([0], dtype=np.int64),
        distinct_pop=distinct_pop,
        M=M,
        fallback_top=fallback_top,
        n_items=n_items,
        exclude_seen=False,
        user_seen_csr=None,
    )
    cands_none_csr = gen_compat_prefix_pop(
        pack=pack,
        query_user_rows=np.array([0], dtype=np.int64),
        distinct_pop=distinct_pop,
        M=M,
        fallback_top=fallback_top,
        n_items=n_items,
        exclude_seen=True,
        user_seen_csr=None,
    )
    np.testing.assert_array_equal(cands_no_csr, cands_none_csr)
