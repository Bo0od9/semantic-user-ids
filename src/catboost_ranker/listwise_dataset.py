"""Build listwise (group, positive + hard negatives) frames for CatBoost."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from ..data import ItemIdMap
from ..retrieval.hard_negatives import (
    build_hard_negative_pool,
    sample_hard_negatives_for_positives,
)
from .sasrec_scores import SasrecScoreProvider


Split = Literal["train", "val"]


def build_listwise_training_frame(
    split_parquet: Path,
    item_id_map: ItemIdMap,
    sasrec_provider: SasrecScoreProvider,
    uid_to_row: dict[int, int],
    *,
    split: Split,
    n_positives: int,
    n_negatives: int,
    top_m_hard_neg: int,
    seed: int,
    uid_block_size: int = 4096,
    exclude_all_user_positives: bool = False,
    all_split_parquets: tuple[Path, Path, Path] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a groupwise (uid, item, label, group_id) frame from a split."""
    if n_negatives < 1:
        raise ValueError(f"n_negatives must be >= 1, got {n_negatives}")
    if top_m_hard_neg <= n_negatives:
        raise ValueError(
            f"top_m_hard_neg={top_m_hard_neg} must exceed n_negatives="
            f"{n_negatives} (need at least one item left after dropping "
            "the positive from the pool)"
        )
    if exclude_all_user_positives and all_split_parquets is None:
        raise ValueError(
            "exclude_all_user_positives=True requires all_split_parquets "
            "= (train, val, test) parquets to gather full per-user positives"
        )

    rng = np.random.default_rng(seed)

    df = pl.scan_parquet(split_parquet).select("uid", "item_id").collect()
    raw_uids = df["uid"].to_numpy().astype(np.int64)
    raw_items = df["item_id"].to_numpy().astype(np.int64)
    keep_mask = np.isin(raw_items, item_id_map.dense_to_raw)
    raw_uids = raw_uids[keep_mask]
    raw_items = raw_items[keep_mask]
    dense_items = item_id_map.to_dense(raw_items)

    presence = sasrec_provider.presence_mask(split)
    pos_user_rows_all = np.fromiter(
        (uid_to_row[int(u)] for u in raw_uids.tolist()),
        dtype=np.int64,
        count=raw_uids.shape[0],
    )
    has_state = presence[pos_user_rows_all]
    if not has_state.all():
        n_dropped = int((~has_state).sum())
        raw_uids = raw_uids[has_state]
        dense_items = dense_items[has_state]
        pos_user_rows_all = pos_user_rows_all[has_state]
        del n_dropped

    n_all = raw_uids.shape[0]
    if n_positives < n_all:
        idx = rng.choice(n_all, size=n_positives, replace=False)
        raw_uids = raw_uids[idx]
        dense_items = dense_items[idx]
        pos_user_rows_all = pos_user_rows_all[idx]
    n_pos = raw_uids.shape[0]
    if n_pos == 0:
        raise RuntimeError(
            f"build_listwise_training_frame: 0 positives kept from "
            f"{split_parquet} after item-id and SASRec-state filtering"
        )

    unique_user_rows, first_idx_per_unique, inverse = np.unique(
        pos_user_rows_all, return_index=True, return_inverse=True,
    )
    pool = build_hard_negative_pool(
        provider=sasrec_provider,
        split=split,
        user_rows=unique_user_rows,
        top_m=top_m_hard_neg,
        exclude_seen_csr=None,
        uid_block_size=uid_block_size,
    )

    user_all_positives_by_pool_row: dict[int, np.ndarray] | None = None
    if exclude_all_user_positives:
        assert all_split_parquets is not None
        uid_to_all_positives = _collect_user_positives(
            all_split_parquets, item_id_map,
        )
        unique_uids_for_pool = raw_uids[first_idx_per_unique]
        user_all_positives_by_pool_row = {
            i: uid_to_all_positives[int(uid)]
            for i, uid in enumerate(unique_uids_for_pool.tolist())
        }

    negatives = sample_hard_negatives_for_positives(
        pool=pool,
        pool_user_index=inverse,
        positive_items=dense_items,
        n_negatives=n_negatives,
        rng=rng,
        user_all_positives=user_all_positives_by_pool_row,
    )

    group_size = 1 + n_negatives
    n_rows = n_pos * group_size
    uids = np.empty(n_rows, dtype=np.int64)
    items = np.empty(n_rows, dtype=np.int64)
    labels = np.empty(n_rows, dtype=np.float32)
    group_ids = np.empty(n_rows, dtype=np.int64)

    for g in range(n_pos):
        offs = g * group_size
        uid_g = int(raw_uids[g])
        uids[offs] = uid_g
        items[offs] = int(dense_items[g])
        labels[offs] = 1.0
        group_ids[offs] = g
        for k in range(n_negatives):
            uids[offs + 1 + k] = uid_g
            items[offs + 1 + k] = int(negatives[g, k])
            labels[offs + 1 + k] = 0.0
            group_ids[offs + 1 + k] = g

    return uids, items, labels, group_ids


def _collect_user_positives(
    parquets: tuple[Path, Path, Path],
    item_id_map: ItemIdMap,
) -> dict[int, np.ndarray]:
    """Union of dense positives per uid across train+val+test parquets."""
    frames = [
        pl.scan_parquet(pq).select("uid", "item_id").collect()
        for pq in parquets
    ]
    df = pl.concat(frames, how="vertical")
    raw_uids = df["uid"].to_numpy().astype(np.int64)
    raw_items = df["item_id"].to_numpy().astype(np.int64)
    keep = np.isin(raw_items, item_id_map.dense_to_raw)
    raw_uids = raw_uids[keep]
    raw_items = raw_items[keep]
    dense_items = item_id_map.to_dense(raw_items)

    out: dict[int, np.ndarray] = {}
    if raw_uids.shape[0] == 0:
        return out
    order = np.argsort(raw_uids, kind="stable")
    sorted_uids = raw_uids[order]
    sorted_items = dense_items[order]
    edges = np.flatnonzero(np.diff(sorted_uids) != 0) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [sorted_uids.shape[0]]])
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        uid = int(sorted_uids[int(s)])
        out[uid] = np.unique(sorted_items[int(s) : int(e)])
    return out


__all__ = [
    "build_listwise_training_frame",
]
