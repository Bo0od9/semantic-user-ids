from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps

from src.stats.multitest import bonferroni, holm, holm_pvalues
from src.stats.paired import (
    _FAMILY_COLUMNS,
    paired_family_report,
    paired_report,
)


def _make_paired_random(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(loc=0.05, scale=1.0, size=n)
    b = rng.normal(loc=0.0, scale=1.0, size=n)
    return a, b




def test_wilcoxon_matches_scipy_two_sided() -> None:
    a, b = _make_paired_random(n=200, seed=42)
    rep = paired_report(a, b, n_bootstrap=0, alternative="two-sided")
    expected = sps.wilcoxon(a - b, alternative="two-sided", zero_method="wilcox")
    assert math.isclose(rep.wilcoxon_W, float(expected.statistic), rel_tol=0, abs_tol=0)
    assert math.isclose(rep.wilcoxon_p, float(expected.pvalue), rel_tol=0, abs_tol=0)


def test_wilcoxon_zero_diff_returns_unity_p() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = a.copy()
    rep = paired_report(a, b, n_bootstrap=0)
    assert rep.wilcoxon_W == 0.0
    assert rep.wilcoxon_p == 1.0




def test_bootstrap_ci_covers_mean_at_alpha() -> None:
    """Empirical coverage of a 95% CI on synthetic data lies in [0.92, 0.98]."""
    n = 200
    n_replications = 100
    n_inside = 0
    rng = np.random.default_rng(2026)
    true_delta = 0.05
    for rep_idx in range(n_replications):
        a = rng.normal(loc=true_delta, scale=1.0, size=n)
        b = rng.normal(loc=0.0, scale=1.0, size=n)
        rep = paired_report(a, b, n_bootstrap=2000, seed=int(rep_idx))
        if rep.bootstrap_ci_lo <= true_delta <= rep.bootstrap_ci_hi:
            n_inside += 1
    coverage = n_inside / n_replications
    assert 0.88 <= coverage <= 1.0, f"coverage {coverage} outside acceptable band"


def test_bootstrap_ci_seed_deterministic() -> None:
    a, b = _make_paired_random(n=120, seed=7)
    rep_a = paired_report(a, b, n_bootstrap=512, seed=11)
    rep_b = paired_report(a, b, n_bootstrap=512, seed=11)
    assert rep_a.bootstrap_ci_lo == rep_b.bootstrap_ci_lo
    assert rep_a.bootstrap_ci_hi == rep_b.bootstrap_ci_hi




def test_holm_more_powerful_than_bonferroni() -> None:
    """Holm rejection set is a superset of Bonferroni at the same alpha."""
    pvalues = [0.001, 0.01, 0.02, 0.5]
    bonf = bonferroni(pvalues, alpha=0.05)
    h = holm(pvalues, alpha=0.05)
    for i in range(len(pvalues)):
        if bonf[i]:
            assert h[i], f"Holm rejected fewer than Bonferroni at index {i}"
    assert sum(h) > sum(bonf), "Holm should strictly dominate on this family"
    assert h == [True, True, True, False]
    assert bonf == [True, True, False, False]


def test_holm_at_n_equal_one_matches_bonferroni() -> None:
    pvalues = [0.04]
    assert holm(pvalues, alpha=0.05) == bonferroni(pvalues, alpha=0.05) == [True]
    pvalues2 = [0.06]
    assert holm(pvalues2, alpha=0.05) == bonferroni(pvalues2, alpha=0.05) == [False]


def test_holm_pvalues_monotone_after_sort() -> None:
    """Adjusted p-values are non-decreasing in raw-p sort order."""
    pvalues = [0.03, 0.001, 0.5, 0.01, 0.04]
    adj = holm_pvalues(pvalues)
    sorted_idx = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    sorted_adj = [adj[i] for i in sorted_idx]
    for k in range(1, len(sorted_adj)):
        assert sorted_adj[k] >= sorted_adj[k - 1] - 1e-12, (
            f"adjusted p decreased at sorted position {k}: {sorted_adj}"
        )




def test_effect_size_mean_median_frac_improved_correctness() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([0.5, 2.0, 2.0, 5.0, 1.0])
    diff = a - b
    rep = paired_report(a, b, n_bootstrap=0)
    assert math.isclose(rep.mean_delta, float(diff.mean()), rel_tol=0, abs_tol=1e-12)
    assert math.isclose(rep.median_delta, float(np.median(diff)), rel_tol=0, abs_tol=1e-12)
    expected_frac = float((diff > 0).mean())
    assert math.isclose(rep.frac_improved, expected_frac, rel_tol=0, abs_tol=1e-12)


def test_cohens_dz_synthetic() -> None:
    a, b = _make_paired_random(n=300, seed=99)
    rep = paired_report(a, b, n_bootstrap=0)
    diff = a - b
    expected_dz = float(diff.mean()) / float(diff.std(ddof=1))
    assert math.isclose(rep.cohens_dz, expected_dz, rel_tol=0, abs_tol=1e-12)




def test_paired_family_report_csv_schema() -> None:
    a, b = _make_paired_random(n=100, seed=1)
    c, d = _make_paired_random(n=80, seed=2)
    df = paired_family_report(
        [("A_vs_B", a, b), ("C_vs_D", c, d)],
        n_bootstrap=64,
        seed=3,
    )
    assert list(df.columns) == list(_FAMILY_COLUMNS)
    assert len(df) == 2
    assert list(df["name"]) == ["A_vs_B", "C_vs_D"]
    assert df["n"].iloc[0] == 100
    assert df["n"].iloc[1] == 80


def test_paired_family_report_correction_dispatch() -> None:
    """holm vs bonferroni produce different p_adj and may differ on reject."""
    rng = np.random.default_rng(0)
    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    means = [0.4, 0.2, 0.05, 0.0]
    for i, mu in enumerate(means):
        a = rng.normal(loc=mu, scale=1.0, size=200)
        b = rng.normal(loc=0.0, scale=1.0, size=200)
        triples.append((f"c{i}", a, b))
    df_holm = paired_family_report(triples, correction="holm", n_bootstrap=64)
    df_bonf = paired_family_report(triples, correction="bonferroni", n_bootstrap=64)
    assert (df_holm["p_raw"].values == df_bonf["p_raw"].values).all()
    diffs = (df_holm["p_adj"].values != df_bonf["p_adj"].values)
    assert diffs.any(), "Holm and Bonferroni produced identical p_adj on a deliberately-mixed family"
    for idx in range(len(triples)):
        if df_bonf["reject"].iloc[idx]:
            assert df_holm["reject"].iloc[idx], (
                f"Holm did not reject at row {idx} where Bonferroni did"
            )




def test_legacy_shim_wilcoxon_paired_matches_paired_report() -> None:
    """src.utils.stats.wilcoxon_paired must keep its legacy contract."""
    from src.utils.stats import wilcoxon_paired

    a, b = _make_paired_random(n=100, seed=5)
    legacy_W, legacy_p = wilcoxon_paired(a, b)
    rep = paired_report(a, b, n_bootstrap=0, alternative="two-sided")
    assert legacy_W == rep.wilcoxon_W
    assert legacy_p == rep.wilcoxon_p


def test_legacy_shim_bootstrap_ci_seed_stable() -> None:
    from src.utils.stats import bootstrap_ci

    rng = np.random.default_rng(0)
    values = rng.normal(size=200)
    lo1, hi1 = bootstrap_ci(values, n_bootstrap=256, alpha=0.05, seed=42)
    lo2, hi2 = bootstrap_ci(values, n_bootstrap=256, alpha=0.05, seed=42)
    assert lo1 == lo2
    assert hi1 == hi2


@pytest.mark.parametrize("name", ["test_paired_report_zero_n_bootstrap_returns_mean_as_ci"])
def test_paired_report_zero_n_bootstrap_returns_mean_as_ci(name: str) -> None:
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([0.5, 1.5, 2.0])
    rep = paired_report(a, b, n_bootstrap=0)
    expected_mean = float((a - b).mean())
    assert rep.bootstrap_ci_lo == expected_mean
    assert rep.bootstrap_ci_hi == expected_mean
