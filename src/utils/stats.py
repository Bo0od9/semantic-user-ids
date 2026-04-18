"""Backwards-compatible shim for the legacy paired-stats API."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.stats.multitest import bonferroni  # noqa: F401  (re-export)
from src.stats.paired import _legacy_bootstrap_ci, _legacy_wilcoxon_paired


def wilcoxon_paired(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> tuple[float, float]:
    """Two-sided paired Wilcoxon. Legacy contract preserved."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    assert arr_a.shape == arr_b.shape, "paired arrays must have the same shape"
    return _legacy_wilcoxon_paired(arr_a, arr_b, "two-sided")


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for ``mean(values)``. Legacy RNG sequence."""
    arr = np.asarray(values, dtype=np.float64)
    assert arr.ndim == 1
    return _legacy_bootstrap_ci(arr, n_bootstrap, alpha, seed)


__all__ = ["bonferroni", "bootstrap_ci", "wilcoxon_paired"]
