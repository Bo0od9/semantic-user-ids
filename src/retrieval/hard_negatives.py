"""Hard-negative pool mining from SASRec top-M (Optional 2 — Hard-negative"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:
    from ..catboost_ranker.sasrec_scores import SasrecScoreProvider

Split = Literal["train", "val", "test"]


def build_hard_negative_pool(
    provider: "SasrecScoreProvider",
    split: Split,
    user_rows: np.ndarray,
    top_m: int,
    *,
    exclude_seen_csr: sp.csr_matrix | None = None,
    uid_block_size: int = 4096,
) -> np.ndarray:
    """Top-``M`` SASRec items per user in a given split state."""
    user_rows = np.asarray(user_rows, dtype=np.int64)
    B = int(user_rows.shape[0])
    n_items = int(provider.item_matrix.shape[0])
    if top_m <= 0:
        raise ValueError(f"top_m must be positive, got {top_m}")
    if top_m > n_items:
        raise ValueError(
            f"top_m={top_m} > n_items={n_items}; cannot draw a strictly "
            "larger pool than the catalog"
        )

    out = np.empty((B, top_m), dtype=np.int64)
    item_ids = np.arange(n_items, dtype=np.int64)

    for s in range(0, B, uid_block_size):
        e = min(s + uid_block_size, B)
        u_block = user_rows[s:e]
        scores = provider.score_full_catalog(split, u_block).astype(np.float64)

        if exclude_seen_csr is not None:
            block_mask = exclude_seen_csr[u_block].toarray() > 0
            if block_mask.shape != scores.shape:
                raise RuntimeError(
                    f"exclude_seen_csr block shape {block_mask.shape} != "
                    f"scores shape {scores.shape} (n_all_users / n_items "
                    "mismatch?)"
                )
            scores = np.where(block_mask, -np.inf, scores)

        order = np.argsort(-scores, axis=1, kind="stable")
        topm = order[:, :top_m]
        out[s:e] = item_ids[topm]

    return out


def sample_hard_negatives_for_positives(
    pool: np.ndarray,
    pool_user_index: np.ndarray,
    positive_items: np.ndarray,
    n_negatives: int,
    rng: np.random.Generator,
    *,
    user_all_positives: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Per-positive negative selection from a precomputed hard-negative pool."""
    pool_user_index = np.asarray(pool_user_index, dtype=np.int64)
    positive_items = np.asarray(positive_items, dtype=np.int64)
    if pool_user_index.shape != positive_items.shape:
        raise ValueError(
            f"pool_user_index shape {pool_user_index.shape} != "
            f"positive_items shape {positive_items.shape}"
        )
    n_positives = int(positive_items.shape[0])
    top_m = int(pool.shape[1])
    if n_negatives < 1:
        raise ValueError(f"n_negatives must be >= 1, got {n_negatives}")
    if n_negatives > top_m - 1:
        raise ValueError(
            f"n_negatives={n_negatives} > top_m - 1 = {top_m - 1}; "
            "cannot draw distinct negatives after excluding the positive"
        )

    out = np.empty((n_positives, n_negatives), dtype=np.int64)
    for r in range(n_positives):
        pool_row = int(pool_user_index[r])
        cand = pool[pool_row]
        if user_all_positives is not None:
            forbidden = user_all_positives[pool_row]
            mask = ~np.isin(cand, forbidden)
        else:
            mask = cand != int(positive_items[r])
        eligible = cand[mask]
        if eligible.shape[0] < n_negatives:
            exclusion_desc = (
                "all user positives"
                if user_all_positives is not None
                else f"positive {int(positive_items[r])}"
            )
            raise RuntimeError(
                f"row {r} (pool_row={pool_row}): only {eligible.shape[0]} "
                f"eligible negatives after excluding {exclusion_desc}, "
                f"need {n_negatives}. Increase top_m_hard_neg."
            )
        idx = rng.choice(eligible.shape[0], size=n_negatives, replace=False)
        out[r] = eligible[idx]
    return out


__all__ = [
    "build_hard_negative_pool",
    "sample_hard_negatives_for_positives",
]
