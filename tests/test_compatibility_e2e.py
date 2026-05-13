from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.semantic_stats.compatibility import (  # noqa: E402
    CompatibilityTable,
    apply_loo_to_user_row,
)


COMPAT_DIR = REPO_ROOT / "artifacts" / "compatibility" / "hsk_user_x_hsk_item_seed42"
DIAG_CSV = REPO_ROOT / "results" / "compatibility_diagnostics.csv"


def _have_artifacts() -> bool:
    return (
        COMPAT_DIR.exists()
        and (COMPAT_DIR / "compat_u3_i3.npz").exists()
        and DIAG_CSV.exists()
    )


pytestmark = pytest.mark.skipif(
    not _have_artifacts(),
    reason="Sprint 1 compatibility artifacts not built — run scripts/build_compatibility_tables.py",
)


def _load_table(du: int, di: int) -> CompatibilityTable:
    z = np.load(COMPAT_DIR / f"compat_u{du}_i{di}.npz")
    return CompatibilityTable(
        compat=z["compat"],
        count_gh=z["count_gh"],
        count_g=z["count_g"],
        count_h=z["count_h"],
        n_total=float(z["n_total"][0]),
        user_group_keys=z["user_group_keys"],
        item_group_keys=z["item_group_keys"],
        user_group_idx=z["user_group_idx"],
        item_group_idx=z["item_group_idx"],
        du=int(z["du"][0]),
        di=int(z["di"][0]),
        alpha=float(z["alpha"][0]),
    )


def test_saved_compat_matches_recomputed_lift() -> None:
    """compat saved on disk must reproduce from count_gh / count_g / count_h."""
    t = _load_table(3, 3)
    eps = 1e-12
    p_h = t.count_h / max(t.n_total, eps)
    cg = t.count_g[:, None]
    cg_safe = np.maximum(cg, eps)
    cond = (t.count_gh / cg_safe + t.alpha * p_h[None, :]) / (1.0 + t.alpha)
    expected = (np.log(np.maximum(cond, eps)) - np.log(np.maximum(p_h, eps))[None, :]).astype(
        np.float32
    )
    np.testing.assert_allclose(t.compat, expected, atol=1e-5)


def test_loo_does_not_explode_for_random_real_user() -> None:
    """apply_loo_to_user_row produces finite values within compat range."""
    t = _load_table(3, 3)
    rng = np.random.default_rng(2026)
    n_users = t.user_group_idx.shape[0]
    user_idx = int(rng.integers(0, n_users))
    listens = np.zeros(t.count_h.shape[0], dtype=np.float64)
    listens[: min(20, t.count_h.shape[0])] = rng.integers(0, 5, size=min(20, t.count_h.shape[0]))
    row = apply_loo_to_user_row(t, user_idx, listens)
    assert np.isfinite(row).all(), "LOO row contains non-finite values"
    assert row.min() >= float(t.compat.min()) - 1.0
    assert row.max() <= float(t.compat.max()) + 1.0


def test_loo_zero_listens_recovers_full_row() -> None:
    """LOO with zero listens must equal the un-corrected row exactly (up to fp32)."""
    t = _load_table(3, 3)
    user_idx = 0
    listens = np.zeros(t.count_h.shape[0], dtype=np.float64)
    row = apply_loo_to_user_row(t, user_idx, listens)
    g = int(t.user_group_idx[user_idx])
    np.testing.assert_allclose(row, t.compat[g], atol=1e-5)


def test_real_lift_beats_permuted_on_u3_i3() -> None:
    """The headline diagnostics row must show real >> permuted at depth (3, 3)."""
    with DIAG_CSV.open() as fh:
        reader = csv.DictReader(fh)
        row = next(r for r in reader if int(r["du"]) == 3 and int(r["di"]) == 3)
    real = float(row["mean_lift_observed"])
    perm = float(row["mean_lift_observed_permuted"])
    delta = float(row["delta_real_minus_permuted"])
    assert real > 1.5 * perm, f"real={real}, permuted={perm} (ratio {real / max(perm, 1e-12):.2f})"
    assert delta > 0.3, f"delta(real - permuted) = {delta} too small"


def test_real_lift_beats_permuted_on_all_depths() -> None:
    """Every (du, di) row in diagnostics CSV must have real > permuted."""
    with DIAG_CSV.open() as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    for r in rows:
        real = float(r["mean_lift_observed"])
        perm_str = r.get("mean_lift_observed_permuted", "")
        if not perm_str:
            continue
        perm = float(perm_str)
        assert real > perm, (
            f"(du={r['du']}, di={r['di']}): real={real} ≤ permuted={perm}"
        )
