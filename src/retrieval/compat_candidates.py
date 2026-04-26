"""User-prefix × item-prefix compatibility candidate generator."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ..semantic_stats.compatibility import (
    loo_safe_user_listens,
    smoothed_loo_lift_block,
)
from .candidates_lib import pad_to_M, pad_to_M_excluding

logger = logging.getLogger(__name__)


__all__ = [
    "CompatPack",
    "CompatControlMode",
    "load_compat_pack",
    "apply_in_memory_controls",
    "compat_score_per_item_block",
    "gen_compat_prefix_pop",
]


CompatControlMode = str

_VALID_CONTROL_MODES = (
    "real",
    "permuted_user",
    "permuted_item",
    "random_hash_user",
    "random_hash_item",
)


@dataclasses.dataclass
class CompatPack:
    """Bundle of artefacts needed to score a (du, di) compat candidate generator."""

    compat: np.ndarray
    user_group_per_row: np.ndarray
    real_user_group_per_row: np.ndarray
    item_group_per_item: np.ndarray
    count_gh: np.ndarray
    count_g: np.ndarray
    count_h: np.ndarray
    n_total: float
    alpha: float
    user_listens_per_item_group: np.ndarray
    du: int
    di: int

    @property
    def n_user_groups(self) -> int:
        return int(self.compat.shape[0])

    @property
    def n_item_groups(self) -> int:
        return int(self.compat.shape[1])


def load_compat_pack(
    compat_dir: Path,
    du: int,
    di: int,
    user_codes_hsk: np.ndarray,
    user_listens_csr: sp.csr_matrix | None,
    n_items: int,
) -> CompatPack:
    """Load ``compat_u{du}_i{di}.npz`` and assemble a :class:`CompatPack`."""
    npz_path = compat_dir / f"compat_u{du}_i{di}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"compat npz not found: {npz_path}")
    z = np.load(npz_path)
    compat = z["compat"].astype(np.float32)
    count_gh = z["count_gh"].astype(np.float64)
    count_g = z["count_g"].astype(np.float64)
    count_h = z["count_h"].astype(np.float64)
    n_total = float(np.asarray(z["n_total"]).reshape(-1)[0])
    alpha = float(np.asarray(z["alpha"]).reshape(-1)[0])
    user_group_keys = z["user_group_keys"]
    item_group_idx = z["item_group_idx"].astype(np.int64)
    if item_group_idx.shape[0] != n_items:
        raise ValueError(
            f"compat ({du},{di}) item_group_idx length {item_group_idx.shape[0]} "
            f"!= n_items {n_items}"
        )

    n_user_rows = user_codes_hsk.shape[0]
    if user_codes_hsk.shape[1] < du:
        raise ValueError(
            f"user_codes_hsk has {user_codes_hsk.shape[1]} levels, need at least {du}"
        )

    prefix_to_g: dict[tuple[int, ...], int] = {
        tuple(int(c) for c in row): i for i, row in enumerate(user_group_keys)
    }
    user_group_per_row = np.full(n_user_rows, -1, dtype=np.int64)
    for u_row in range(n_user_rows):
        key = tuple(int(c) for c in user_codes_hsk[u_row, :du])
        user_group_per_row[u_row] = prefix_to_g.get(key, -1)
    n_resolved = int((user_group_per_row >= 0).sum())
    if n_resolved < n_user_rows:
        logger.info(
            "compat (%d, %d): %d / %d user prefixes resolved against saved table; "
            "rest get compat=0",
            du, di, n_resolved, n_user_rows,
        )

    n_item_groups = int(count_h.shape[0])
    if user_listens_csr is not None:
        if user_listens_csr.shape != (n_user_rows, n_items):
            raise ValueError(
                f"user_listens_csr shape {user_listens_csr.shape} != "
                f"({n_user_rows}, {n_items})"
            )
        S_item_real = sp.csr_matrix(
            (
                np.ones(n_items, dtype=np.float64),
                (np.arange(n_items, dtype=np.int64), item_group_idx),
            ),
            shape=(n_items, n_item_groups),
        )
        user_listens_per_item_group = np.asarray(
            (user_listens_csr.astype(np.float64) @ S_item_real).todense(),
            dtype=np.float64,
        )
    else:
        user_listens_per_item_group = np.zeros(
            (n_user_rows, n_item_groups), dtype=np.float64
        )

    return CompatPack(
        compat=compat,
        user_group_per_row=user_group_per_row,
        real_user_group_per_row=user_group_per_row.copy(),
        item_group_per_item=item_group_idx,
        count_gh=count_gh,
        count_g=count_g,
        count_h=count_h,
        n_total=n_total,
        alpha=alpha,
        user_listens_per_item_group=user_listens_per_item_group,
        du=int(du),
        di=int(di),
    )


def apply_in_memory_controls(
    pack: CompatPack,
    mode: CompatControlMode,
    seed: int,
) -> CompatPack:
    """Return a NEW :class:`CompatPack` with permuted/random-hash lookups."""
    if mode not in _VALID_CONTROL_MODES:
        raise ValueError(
            f"unknown CompatControlMode {mode!r}; expected one of {_VALID_CONTROL_MODES}"
        )
    if mode == "real":
        return pack

    user_group_per_row = pack.user_group_per_row.copy()
    item_group_per_item = pack.item_group_per_item.copy()
    user_listens = pack.user_listens_per_item_group.copy()
    n_users = user_group_per_row.shape[0]
    n_items = item_group_per_item.shape[0]

    if mode == "permuted_user":
        rng = np.random.default_rng(int(seed) + 991 * pack.du)
        perm = rng.permutation(n_users)
        user_group_per_row = user_group_per_row[perm]
    elif mode == "random_hash_user":
        rng = np.random.default_rng(int(seed) + 1979 * pack.du)
        user_group_per_row = rng.integers(
            0, pack.n_user_groups, size=n_users, dtype=np.int64
        )
    elif mode == "permuted_item":
        rng = np.random.default_rng(int(seed) + 1297 * pack.di)
        perm = rng.permutation(n_items)
        item_group_per_item = item_group_per_item[perm]
    elif mode == "random_hash_item":
        rng = np.random.default_rng(int(seed) + 1721 * pack.di)
        item_group_per_item = rng.integers(
            0, pack.n_item_groups, size=n_items, dtype=np.int64
        )

    return CompatPack(
        compat=pack.compat,
        user_group_per_row=user_group_per_row,
        real_user_group_per_row=pack.real_user_group_per_row.copy(),
        item_group_per_item=item_group_per_item,
        count_gh=pack.count_gh,
        count_g=pack.count_g,
        count_h=pack.count_h,
        n_total=pack.n_total,
        alpha=pack.alpha,
        user_listens_per_item_group=user_listens,
        du=pack.du,
        di=pack.di,
    )


def compat_score_per_item_block(
    pack: CompatPack,
    user_rows: np.ndarray,
) -> np.ndarray:
    """Per-user LOO compat scores expanded to ``(B, n_items)``."""
    user_rows = np.asarray(user_rows, dtype=np.int64)
    B = user_rows.shape[0]
    n_items = pack.item_group_per_item.shape[0]
    out = np.zeros((B, n_items), dtype=np.float32)
    g = pack.user_group_per_row[user_rows]
    valid = g >= 0
    if not valid.any():
        return out
    idx = np.where(valid)[0]
    u_valid = user_rows[idx]
    listens_block = loo_safe_user_listens(
        lookup_g=pack.user_group_per_row[u_valid],
        real_g=pack.real_user_group_per_row[u_valid],
        user_listens_block=pack.user_listens_per_item_group[u_valid],
    )
    loo_rows = smoothed_loo_lift_block(
        g_block=pack.user_group_per_row[u_valid],
        count_gh=pack.count_gh,
        count_g=pack.count_g,
        count_h=pack.count_h,
        n_total=pack.n_total,
        alpha=pack.alpha,
        user_listens_block=listens_block,
    )
    out[idx] = loo_rows[:, pack.item_group_per_item]
    return out


@dataclasses.dataclass
class _ItemGroupTopPop:
    """Cache: per item-group → items sorted by ``distinct_pop`` DESC + id ASC."""

    items_sorted_by_pop: dict[int, np.ndarray]


def _build_group_pop_index(
    pack: CompatPack,
    distinct_pop: np.ndarray,
) -> _ItemGroupTopPop:
    """Build per-group sorted-by-popularity item lists for ``pack``."""
    n_groups = pack.n_item_groups
    out: dict[int, np.ndarray] = {}
    for h in range(n_groups):
        items = np.where(pack.item_group_per_item == h)[0].astype(np.int64)
        if items.size == 0:
            out[h] = items
            continue
        ord_h = np.lexsort((items, -distinct_pop[items]))
        out[h] = items[ord_h]
    return _ItemGroupTopPop(items_sorted_by_pop=out)


def gen_compat_prefix_pop(
    pack: CompatPack,
    query_user_rows: np.ndarray,
    distinct_pop: np.ndarray,
    M: int,
    fallback_top: np.ndarray,
    n_items: int,
    *,
    group_pop_index: _ItemGroupTopPop | None = None,
    block_size: int = 1024,
    use_loo: bool = True,
    exclude_seen: bool = False,
    user_seen_csr: sp.csr_matrix | None = None,
) -> np.ndarray:
    """Top-M candidates per query user via top item-prefixes × top-pop within group."""
    query_user_rows = np.asarray(query_user_rows, dtype=np.int64)
    n_q = query_user_rows.shape[0]
    out = np.zeros((n_q, M), dtype=np.int64)
    if n_q == 0:
        return out

    distinct_pop = np.asarray(distinct_pop, dtype=np.int64)
    if distinct_pop.shape[0] != n_items:
        raise ValueError(
            f"distinct_pop length {distinct_pop.shape[0]} != n_items {n_items}"
        )
    fallback_top = np.asarray(fallback_top, dtype=np.int64)

    if group_pop_index is None:
        group_pop_index = _build_group_pop_index(pack, distinct_pop)
    items_by_h = group_pop_index.items_sorted_by_pop

    fb_arr = fallback_top.astype(np.int64)

    for s in range(0, n_q, block_size):
        e = min(s + block_size, n_q)
        block_rows = query_user_rows[s:e]
        g_block = pack.user_group_per_row[block_rows]
        valid = g_block >= 0
        if valid.any():
            valid_g = g_block[valid]
            if use_loo:
                listens_block = loo_safe_user_listens(
                    lookup_g=valid_g,
                    real_g=pack.real_user_group_per_row[block_rows[valid]],
                    user_listens_block=pack.user_listens_per_item_group[block_rows[valid]],
                )
                compat_rows = smoothed_loo_lift_block(
                    g_block=valid_g,
                    count_gh=pack.count_gh,
                    count_g=pack.count_g,
                    count_h=pack.count_h,
                    n_total=pack.n_total,
                    alpha=pack.alpha,
                    user_listens_block=listens_block,
                )
            else:
                compat_rows = pack.compat[valid_g]
        else:
            compat_rows = np.zeros((0, pack.n_item_groups), dtype=np.float32)

        valid_pos = 0
        for j in range(e - s):
            u_row = int(block_rows[j])
            seen_set: set[int] | None = None
            if exclude_seen and user_seen_csr is not None:
                row_start = user_seen_csr.indptr[u_row]
                row_end = user_seen_csr.indptr[u_row + 1]
                seen_items = user_seen_csr.indices[row_start:row_end]
                if seen_items.size > 0:
                    seen_set = set(int(x) for x in seen_items.tolist())

            if not valid[j]:
                if seen_set:
                    out[s + j] = pad_to_M_excluding(
                        np.empty(0, dtype=np.int64),
                        fb_arr,
                        M,
                        n_items=n_items,
                        forbidden=seen_set,
                    )
                else:
                    out[s + j] = fb_arr[:M]
                continue
            compat_row = compat_rows[valid_pos]
            valid_pos += 1
            group_order = np.lexsort(
                (np.arange(pack.n_item_groups, dtype=np.int64), -compat_row)
            )
            cand_list: list[np.ndarray] = []
            cand_count = 0
            for h in group_order.tolist():
                items_h = items_by_h.get(int(h))
                if items_h is None or items_h.size == 0:
                    continue
                if seen_set:
                    items_h = items_h[
                        np.fromiter((int(x) not in seen_set for x in items_h.tolist()),
                                    dtype=bool, count=items_h.size)
                    ]
                    if items_h.size == 0:
                        continue
                cand_list.append(items_h)
                cand_count += items_h.size
                if cand_count >= M:
                    break
            if cand_list:
                primary = np.concatenate(cand_list)
                seen_arr = np.zeros(n_items, dtype=bool)
                dedup_idx = np.empty(min(primary.shape[0], M), dtype=np.int64)
                k = 0
                for it in primary.tolist():
                    it_i = int(it)
                    if not seen_arr[it_i]:
                        seen_arr[it_i] = True
                        dedup_idx[k] = it_i
                        k += 1
                        if k >= M:
                            break
                primary = dedup_idx[:k]
            else:
                primary = np.empty(0, dtype=np.int64)
            if seen_set:
                out[s + j] = pad_to_M_excluding(
                    primary, fb_arr, M, n_items=n_items, forbidden=seen_set
                )
            else:
                out[s + j] = pad_to_M(primary, fb_arr, M, n_items=n_items)
    return out
