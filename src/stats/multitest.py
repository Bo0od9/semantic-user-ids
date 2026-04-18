"""Family-wise multiple-comparison correction helpers."""

from __future__ import annotations

from collections.abc import Sequence


def bonferroni(
    pvalues: Sequence[float],
    alpha: float = 0.05,
    n: int | None = None,
) -> list[bool]:
    """Bonferroni rejection decisions for a family of comparisons."""
    pvs = list(pvalues)
    if n is None:
        n = len(pvs)
    if n <= 0:
        return [False] * len(pvs)
    threshold = alpha / n
    return [p < threshold for p in pvs]


def holm(
    pvalues: Sequence[float],
    alpha: float = 0.05,
) -> list[bool]:
    """Holm step-down rejection decisions for a family of comparisons."""
    pvs = list(pvalues)
    n = len(pvs)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvs[i])
    rejected_sorted: list[bool] = [False] * n
    for k_zero, idx in enumerate(order):
        threshold = alpha / (n - k_zero)
        if pvs[idx] < threshold:
            rejected_sorted[k_zero] = True
        else:
            break
    out = [False] * n
    for k_zero, idx in enumerate(order):
        out[idx] = rejected_sorted[k_zero]
    return out


def holm_pvalues(pvalues: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values in input order."""
    pvs = list(pvalues)
    n = len(pvs)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvs[i])
    adj_sorted: list[float] = [0.0] * n
    running_max = 0.0
    for k_zero, idx in enumerate(order):
        candidate = (n - k_zero) * pvs[idx]
        running_max = max(running_max, candidate)
        adj_sorted[k_zero] = min(1.0, running_max)
    out = [0.0] * n
    for k_zero, idx in enumerate(order):
        out[idx] = adj_sorted[k_zero]
    return out


__all__ = ["bonferroni", "holm", "holm_pvalues"]
