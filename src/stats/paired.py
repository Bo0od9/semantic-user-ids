"""Paired-statistics façade for multi-seed experiments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats as _sps

from .multitest import bonferroni, holm, holm_pvalues


@dataclass(frozen=True)
class PairedReport:
    """Single paired-comparison summary."""

    n_paired: int
    mean_delta: float
    median_delta: float
    frac_improved: float
    wilcoxon_W: float
    wilcoxon_p: float
    bootstrap_ci_lo: float
    bootstrap_ci_hi: float
    cohens_dz: float

    def to_csv_row(self, prefix: str = "") -> dict[str, float | int]:
        """Flatten to a dict suitable for ``pd.DataFrame([row])``."""
        out: dict[str, float | int] = {}
        for k, v in asdict(self).items():
            out[f"{prefix}{k}"] = v
        return out


def _wilcoxon_paired(
    a: np.ndarray,
    b: np.ndarray,
    alternative: Literal["two-sided", "greater", "less"],
) -> tuple[float, float]:
    """Wilcoxon signed-rank paired test with legacy zero-diff behaviour."""
    diff = a - b
    if np.all(diff == 0.0):
        return 0.0, 1.0
    result = _sps.wilcoxon(diff, alternative=alternative, zero_method="wilcox")
    return float(result.statistic), float(result.pvalue)


def _bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int,
    alpha: float,
    seed: int,
) -> tuple[float, float]:
    """Percentile bootstrap CI for ``mean(values)``."""
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        means[i] = values[idx].mean()
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return lo, hi


_legacy_wilcoxon_paired = _wilcoxon_paired
_legacy_bootstrap_ci = _bootstrap_ci


def paired_report(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    seed: int = 0,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> PairedReport:
    """Paired comparison summary for two equally-shaped samples."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    assert arr_a.shape == arr_b.shape, "paired arrays must have the same shape"
    assert arr_a.ndim == 1, "paired arrays must be 1-D"
    diff = arr_a - arr_b
    n = int(arr_a.shape[0])
    mean_delta = float(diff.mean()) if n > 0 else 0.0
    median_delta = float(np.median(diff)) if n > 0 else 0.0
    frac_improved = float((diff > 0).mean()) if n > 0 else 0.0
    W, p = _wilcoxon_paired(arr_a, arr_b, alternative)
    if n_bootstrap > 0 and n > 0:
        lo, hi = _bootstrap_ci(diff, n_bootstrap, alpha, seed)
    else:
        lo, hi = mean_delta, mean_delta
    if n > 1:
        std_diff = float(diff.std(ddof=1))
        dz = mean_delta / std_diff if std_diff > 0.0 else 0.0
    else:
        dz = 0.0
    return PairedReport(
        n_paired=n,
        mean_delta=mean_delta,
        median_delta=median_delta,
        frac_improved=frac_improved,
        wilcoxon_W=W,
        wilcoxon_p=p,
        bootstrap_ci_lo=lo,
        bootstrap_ci_hi=hi,
        cohens_dz=dz,
    )


_FAMILY_COLUMNS = (
    "name",
    "n",
    "mean_delta",
    "median_delta",
    "frac_improved",
    "ci_lo",
    "ci_hi",
    "cohens_dz",
    "p_raw",
    "p_adj",
    "reject",
)


def paired_family_report(
    comparisons: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    alpha: float = 0.05,
    correction: Literal["holm", "bonferroni"] = "holm",
    n_bootstrap: int = 1000,
    seed: int = 0,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> pd.DataFrame:
    """Family of paired comparisons with multi-test correction."""
    if len(comparisons) == 0:
        return pd.DataFrame(columns=list(_FAMILY_COLUMNS))
    reports: list[PairedReport] = []
    names: list[str] = []
    for name, a, b in comparisons:
        rep = paired_report(
            a,
            b,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            seed=seed,
            alternative=alternative,
        )
        reports.append(rep)
        names.append(name)
    raw = [r.wilcoxon_p for r in reports]
    if correction == "holm":
        adj = holm_pvalues(raw)
        reject = holm(raw, alpha=alpha)
    elif correction == "bonferroni":
        n = len(raw)
        adj = [min(1.0, p * n) for p in raw]
        reject = bonferroni(raw, alpha=alpha)
    else:
        raise ValueError(f"unknown correction: {correction!r}")
    rows = [
        {
            "name": names[i],
            "n": reports[i].n_paired,
            "mean_delta": reports[i].mean_delta,
            "median_delta": reports[i].median_delta,
            "frac_improved": reports[i].frac_improved,
            "ci_lo": reports[i].bootstrap_ci_lo,
            "ci_hi": reports[i].bootstrap_ci_hi,
            "cohens_dz": reports[i].cohens_dz,
            "p_raw": reports[i].wilcoxon_p,
            "p_adj": adj[i],
            "reject": bool(reject[i]),
        }
        for i in range(len(reports))
    ]
    return pd.DataFrame(rows, columns=list(_FAMILY_COLUMNS))


__all__ = [
    "PairedReport",
    "paired_family_report",
    "paired_report",
]
