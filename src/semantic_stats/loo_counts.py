"""Compatibility-table wrapper over :class:`PrefixLOORanker`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple, Sequence

import numpy as np

from src.retrieval.leave_one_out import PrefixLOORanker


PolicyReason = Literal["primary", "backed_off", "fallback"]


@dataclass(frozen=True)
class SmoothingPolicy:
    """Count-vector smoothing toward a prior reference distribution."""

    kind: Literal["none", "laplace", "dirichlet"] = "none"
    alpha: float = 0.0

    def apply(
        self,
        counts: np.ndarray,
        group_size: int,
        prior: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return a smoothed score vector. Never mutates ``counts``."""
        if self.kind == "none" or self.alpha == 0.0:
            return counts.astype(np.float64, copy=True)
        if self.kind == "laplace":
            n_items = counts.shape[0]
            denom = max(float(group_size), 0.0) + self.alpha * n_items
            return (counts.astype(np.float64) + self.alpha) / denom if denom > 0 else counts.astype(np.float64, copy=True)
        if self.kind == "dirichlet":
            if prior is None:
                raise ValueError("dirichlet smoothing requires a prior vector")
            assert prior.shape == counts.shape, "prior must match counts shape"
            denom = max(float(group_size), 0.0) + self.alpha
            return (counts.astype(np.float64) + self.alpha * prior.astype(np.float64)) / denom if denom > 0 else counts.astype(np.float64, copy=True)
        raise ValueError(f"unknown smoothing kind: {self.kind!r}")


@dataclass(frozen=True)
class ThresholdPolicy:
    """Below-threshold policy for compatibility queries."""

    min_group_size: int = 0
    min_distinct_users: int = 0
    fallback: Literal["mostpop", "uniform", "zero", "skip"] = "mostpop"

    def passes(self, eff_group_size: int, eff_distinct: int | None = None) -> bool:
        """True iff the query meets both thresholds."""
        if eff_group_size < self.min_group_size:
            return False
        if eff_distinct is not None and eff_distinct < self.min_distinct_users:
            return False
        return True


class FallbackResolver:
    """Holds precomputed fallback vectors used by :class:`ThresholdPolicy`."""

    def __init__(
        self,
        n_items: int,
        mostpop: np.ndarray | None = None,
    ) -> None:
        self.n_items = int(n_items)
        if mostpop is not None:
            assert mostpop.shape == (self.n_items,), "mostpop shape mismatch"
            self._mostpop = mostpop.astype(np.float64, copy=True)
        else:
            self._mostpop = np.zeros(self.n_items, dtype=np.float64)
        self._uniform = np.full(self.n_items, 1.0 / self.n_items, dtype=np.float64)
        self._zero = np.zeros(self.n_items, dtype=np.float64)

    def resolve(self, kind: Literal["mostpop", "uniform", "zero", "skip"]) -> np.ndarray:
        if kind == "mostpop":
            return self._mostpop.copy()
        if kind == "uniform":
            return self._uniform.copy()
        if kind == "zero" or kind == "skip":
            return self._zero.copy()
        raise ValueError(f"unknown fallback kind: {kind!r}")

    @property
    def mostpop(self) -> np.ndarray:
        return self._mostpop


class CompatibilityRow(NamedTuple):
    """Output of :func:`loo_compatibility_row`."""

    score_vec: np.ndarray
    eff_group_size: int
    level_used: int
    policy_reason: PolicyReason


def loo_compatibility_row(
    ranker: PrefixLOORanker,
    uid: int,
    code: np.ndarray,
    *,
    depth: int,
    smoothing: SmoothingPolicy = SmoothingPolicy(),
    threshold: ThresholdPolicy = ThresholdPolicy(),
    resolver: FallbackResolver | None = None,
) -> CompatibilityRow:
    """Compute one compatibility row for query user ``uid`` at ``depth``."""
    score_vec, eff_group_size = ranker.score_vector_distinct(uid, code, depth)
    if threshold.passes(eff_group_size):
        smoothed = smoothing.apply(score_vec, eff_group_size, prior=resolver.mostpop if resolver is not None else None)
        return CompatibilityRow(
            score_vec=smoothed,
            eff_group_size=eff_group_size,
            level_used=depth,
            policy_reason="primary",
        )
    if resolver is None:
        raise ValueError(
            "threshold rejected this row but no FallbackResolver was supplied; "
            "construct one with FallbackResolver(n_items, mostpop=...) and pass it explicitly"
        )
    if threshold.fallback == "skip":
        return CompatibilityRow(
            score_vec=resolver.resolve("zero"),
            eff_group_size=eff_group_size,
            level_used=depth,
            policy_reason="backed_off",
        )
    return CompatibilityRow(
        score_vec=resolver.resolve(threshold.fallback),
        eff_group_size=eff_group_size,
        level_used=depth,
        policy_reason="fallback",
    )


def build_compatibility_table(
    uids: np.ndarray,
    codes: np.ndarray,
    ranker: PrefixLOORanker,
    *,
    depths: Sequence[int],
    smoothing: SmoothingPolicy = SmoothingPolicy(),
    threshold: ThresholdPolicy = ThresholdPolicy(),
    resolver: FallbackResolver | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised batch entry for compatibility tables."""
    if len(depths) == 0:
        raise ValueError("depths must contain at least one prefix depth")
    n_q = uids.shape[0]
    assert codes.shape[0] == n_q, "uids and codes must have matching length"
    n_items = ranker.M.shape[1]
    scores = np.zeros((n_q, n_items), dtype=np.float64)
    eff_sizes = np.zeros(n_q, dtype=np.int64)
    levels = np.zeros(n_q, dtype=np.int64)
    for i in range(n_q):
        uid_i = int(uids[i])
        code_i = codes[i]
        winning: CompatibilityRow | None = None
        for d in depths:
            row = loo_compatibility_row(
                ranker,
                uid_i,
                code_i,
                depth=d,
                smoothing=smoothing,
                threshold=threshold,
                resolver=resolver,
            )
            if row.policy_reason == "primary":
                winning = row
                break
            winning = row
        assert winning is not None
        scores[i] = winning.score_vec
        eff_sizes[i] = winning.eff_group_size
        levels[i] = winning.level_used
    return scores, eff_sizes, levels


def candidate_generation_guard(
    ranker: PrefixLOORanker,
    uid: int,
    code: np.ndarray,
    *,
    depth: int,
    k: int,
    fallback: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Assertion-checked candidate-gen wrapper."""
    uids = np.array([uid], dtype=np.int64)
    split_codes = code[np.newaxis, :]
    items, scores, sizes = ranker.rank(uids, split_codes, depth, k, fallback)
    assert items.shape == (1, k), f"unexpected items shape: {items.shape}"
    assert scores.shape == (1, k), f"unexpected scores shape: {scores.shape}"
    self_idx = ranker.train_uid_to_idx.get(int(uid))
    if self_idx is not None and sizes[0] > 0:
        prefix_tuple = tuple(int(x) for x in code[:depth])
        cached = ranker._cache.get((depth, prefix_tuple))
        if cached is not None:
            sorted_group = cached[1]
            self_in_group = bool(
                sorted_group.size > 0
                and sorted_group[int(np.searchsorted(sorted_group, int(self_idx)))
                                 % max(sorted_group.size, 1)]
                == int(self_idx)
            )
            if self_in_group:
                self_listens = np.asarray(ranker.M[int(self_idx)].todense()).flatten()
                self_only_items = np.where(self_listens > 0)[0]
                if self_only_items.size > 0:
                    group_idx = cached[0]
                    others_idx = group_idx[group_idx != int(self_idx)]
                    if others_idx.size > 0:
                        from src.retrieval.leave_one_out import group_count_vector

                        others_counts = group_count_vector(others_idx, ranker.M)
                        for it in items[0]:
                            if int(it) in self_only_items.tolist():
                                assert others_counts[int(it)] > 0, (
                                    f"item {int(it)} appears in top-K but only the "
                                    f"query user listened to it — LOO guard violated"
                                )
    return items[0], scores[0]


__all__ = [
    "CompatibilityRow",
    "FallbackResolver",
    "PolicyReason",
    "SmoothingPolicy",
    "ThresholdPolicy",
    "build_compatibility_table",
    "candidate_generation_guard",
    "loo_compatibility_row",
]
