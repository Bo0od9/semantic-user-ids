"""User-prefix × item-prefix compatibility tables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


def _prefix_keys(codes: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(group_idx_per_row, unique_keys, n_groups)`` for prefix depth."""
    if depth <= 0 or depth > codes.shape[1]:
        raise ValueError(
            f"depth {depth} outside of valid range [1, {codes.shape[1]}]"
        )
    prefix = codes[:, :depth]
    keys, inverse = np.unique(prefix, axis=0, return_inverse=True)
    return inverse.astype(np.int64), keys, int(keys.shape[0])


def _aggregate_columns(
    M: csr_matrix,
    item_group_idx: np.ndarray,
    n_item_groups: int,
) -> csr_matrix:
    """Sum CSR columns by ``item_group_idx`` → ``csr(n_users, n_item_groups)``."""
    n_items = M.shape[1]
    if item_group_idx.shape[0] != n_items:
        raise ValueError(
            f"item_group_idx length {item_group_idx.shape[0]} != n_items {n_items}"
        )
    rows = np.arange(n_items, dtype=np.int64)
    cols = item_group_idx.astype(np.int64, copy=False)
    data = np.ones(n_items, dtype=np.float64)
    S = csr_matrix(
        (data, (rows, cols)),
        shape=(n_items, n_item_groups),
    )
    return (M @ S).tocsr()


def _aggregate_rows(
    M_grouped_cols: csr_matrix,
    user_group_idx: np.ndarray,
    n_user_groups: int,
) -> np.ndarray:
    """Sum CSR rows by ``user_group_idx`` → dense ``(n_user_groups, n_item_groups)``."""
    n_users, n_item_groups = M_grouped_cols.shape
    if user_group_idx.shape[0] != n_users:
        raise ValueError(
            f"user_group_idx length {user_group_idx.shape[0]} != n_users {n_users}"
        )
    out = np.zeros((n_user_groups, n_item_groups), dtype=np.float64)
    M_dense_rows = M_grouped_cols.toarray()
    np.add.at(out, user_group_idx, M_dense_rows)
    return out


@dataclass
class CompatibilityTable:
    """Result of :func:`build_compatibility_table`."""

    compat: np.ndarray
    count_gh: np.ndarray
    count_g: np.ndarray
    count_h: np.ndarray
    n_total: float
    user_group_keys: np.ndarray
    item_group_keys: np.ndarray
    user_group_idx: np.ndarray
    item_group_idx: np.ndarray
    du: int
    di: int
    alpha: float

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {
            "compat": self.compat,
            "count_gh": self.count_gh,
            "count_g": self.count_g,
            "count_h": self.count_h,
            "n_total": np.asarray([self.n_total], dtype=np.float64),
            "user_group_keys": self.user_group_keys,
            "item_group_keys": self.item_group_keys,
            "user_group_idx": self.user_group_idx,
            "item_group_idx": self.item_group_idx,
            "du": np.asarray([self.du], dtype=np.int64),
            "di": np.asarray([self.di], dtype=np.int64),
            "alpha": np.asarray([self.alpha], dtype=np.float64),
        }


def _smoothed_compat(
    count_gh: np.ndarray,
    count_g: np.ndarray,
    count_h: np.ndarray,
    n_total: float,
    alpha: float,
    eps: float = 1.0e-12,
) -> np.ndarray:
    """Element-wise smoothed log-lift table."""
    p_h = count_h / max(n_total, eps)
    cg = count_g[:, None]
    cg_safe = np.maximum(cg, eps)
    cond = (count_gh / cg_safe + alpha * p_h[None, :]) / (1.0 + alpha)
    log_cond = np.log(np.maximum(cond, eps))
    log_marginal = np.log(np.maximum(p_h, eps))[None, :]
    out = log_cond - log_marginal
    return out.astype(np.float32)


def build_compatibility_table(
    user_codes: np.ndarray,
    item_codes: np.ndarray,
    M: csr_matrix,
    *,
    du: int,
    di: int,
    alpha: float = 1.0,
) -> CompatibilityTable:
    """Joint count + smoothed compatibility table for ``(du, di)``."""
    if user_codes.shape[0] != M.shape[0]:
        raise ValueError(
            f"user_codes rows {user_codes.shape[0]} != M rows {M.shape[0]}"
        )
    if item_codes.shape[0] != M.shape[1]:
        raise ValueError(
            f"item_codes rows {item_codes.shape[0]} != M cols {M.shape[1]}"
        )
    user_group_idx, user_keys, n_user_groups = _prefix_keys(user_codes, du)
    item_group_idx, item_keys, n_item_groups = _prefix_keys(item_codes, di)
    M_grouped_cols = _aggregate_columns(M, item_group_idx, n_item_groups)
    count_gh = _aggregate_rows(M_grouped_cols, user_group_idx, n_user_groups)
    count_g = count_gh.sum(axis=1)
    count_h = count_gh.sum(axis=0)
    n_total = float(count_gh.sum())
    compat = _smoothed_compat(count_gh, count_g, count_h, n_total, float(alpha))
    return CompatibilityTable(
        compat=compat,
        count_gh=count_gh,
        count_g=count_g,
        count_h=count_h,
        n_total=n_total,
        user_group_keys=user_keys,
        item_group_keys=item_keys,
        user_group_idx=user_group_idx,
        item_group_idx=item_group_idx,
        du=int(du),
        di=int(di),
        alpha=float(alpha),
    )


def smoothed_loo_lift_block(
    *,
    g_block: np.ndarray,
    count_gh: np.ndarray,
    count_g: np.ndarray,
    count_h: np.ndarray,
    n_total: float,
    alpha: float,
    user_listens_block: np.ndarray,
) -> np.ndarray:
    """Vectorised LOO log-lift rows for a block of users."""
    cg_h = count_gh[g_block] - user_listens_block
    cg = count_g[g_block] - user_listens_block.sum(axis=1)
    p_h = count_h / max(float(n_total), 1.0e-12)
    cg_safe = np.maximum(cg, 1.0e-12)[:, None]
    cond = (cg_h / cg_safe + float(alpha) * p_h[None, :]) / (1.0 + float(alpha))
    cond = np.maximum(cond, 1.0e-12)
    p_h_safe = np.maximum(p_h, 1.0e-12)
    return (np.log(cond) - np.log(p_h_safe[None, :])).astype(np.float32)


def loo_safe_user_listens(
    lookup_g: np.ndarray,
    real_g: np.ndarray,
    user_listens_block: np.ndarray,
) -> np.ndarray:
    """Mask listens for users whose lookup group differs from their real group."""
    out = user_listens_block.copy()
    mismatch = lookup_g != real_g
    if mismatch.any():
        out[mismatch] = 0.0
    return out


def apply_loo_to_user_row(
    table: CompatibilityTable,
    user_idx: int,
    user_listens_per_item_group: np.ndarray,
) -> np.ndarray:
    """Recompute the compat row for ``user_idx`` with self contribution dropped."""
    g = int(table.user_group_idx[user_idx])
    out = smoothed_loo_lift_block(
        g_block=np.asarray([g], dtype=np.int64),
        count_gh=table.count_gh,
        count_g=table.count_g,
        count_h=table.count_h,
        n_total=table.n_total,
        alpha=table.alpha,
        user_listens_block=user_listens_per_item_group[None, :],
    )
    return out[0]


def apply_loo_to_block(
    table: CompatibilityTable,
    user_indices: np.ndarray,
    user_listens_block: np.ndarray,
) -> np.ndarray:
    """Vectorised :func:`apply_loo_to_user_row` for a block of query users."""
    g_block = table.user_group_idx[np.asarray(user_indices, dtype=np.int64)]
    return smoothed_loo_lift_block(
        g_block=g_block,
        count_gh=table.count_gh,
        count_g=table.count_g,
        count_h=table.count_h,
        n_total=table.n_total,
        alpha=table.alpha,
        user_listens_block=user_listens_block,
    )


def apply_loo_full(
    table: CompatibilityTable,
    user_idx: int,
    user_listens_per_item_group: np.ndarray,
) -> np.ndarray:
    """Like :func:`apply_loo_to_user_row` but also subtracts user from ``count_h`` and ``N``."""
    g = int(table.user_group_idx[user_idx])
    cg_h = table.count_gh[g] - user_listens_per_item_group
    cg = float(table.count_g[g] - user_listens_per_item_group.sum())
    ch = table.count_h - user_listens_per_item_group
    n = float(table.n_total - user_listens_per_item_group.sum())
    p_h = ch / max(n, 1.0e-12)
    cg_safe = max(cg, 1.0e-12)
    cond = (cg_h / cg_safe + table.alpha * p_h) / (1.0 + table.alpha)
    cond = np.maximum(cond, 1.0e-12)
    p_h_safe = np.maximum(p_h, 1.0e-12)
    return (np.log(cond) - np.log(p_h_safe)).astype(np.float32)


def expand_compat_to_items(
    compat_row_per_item_group: np.ndarray,
    item_group_idx: np.ndarray,
) -> np.ndarray:
    """Expand a ``(n_item_groups,)`` row into a per-item ``(n_items,)`` vector."""
    return compat_row_per_item_group[item_group_idx].astype(np.float32, copy=True)


__all__ = [
    "CompatibilityTable",
    "apply_loo_full",
    "apply_loo_to_block",
    "apply_loo_to_user_row",
    "build_compatibility_table",
    "expand_compat_to_items",
    "smoothed_loo_lift_block",
]
