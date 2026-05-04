"""Feature construction for the CatBoost ranker."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import polars as pl

from ..data import ItemIdMap


@dataclasses.dataclass
class ItemFeatures:
    """Dense item feature matrix indexed by dense ``item_id``."""

    feature_names: list[str]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        assert self.matrix.ndim == 2
        assert self.matrix.shape[1] == len(self.feature_names)

    @property
    def n_items(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.matrix.shape[1])


@dataclasses.dataclass
class UserFeatures:
    """Per-user scalar feature matrix indexed by raw ``uid``."""

    feature_names: list[str]
    matrix: np.ndarray
    uid_to_row: dict[int, int]

    def __post_init__(self) -> None:
        assert self.matrix.ndim == 2
        assert self.matrix.shape[1] == len(self.feature_names)
        assert self.matrix.shape[0] == len(self.uid_to_row)

    def row_for(self, uid: int) -> int:
        return self.uid_to_row[int(uid)]

    def lookup(self, uids: np.ndarray) -> np.ndarray:
        idx = np.asarray([self.uid_to_row[int(u)] for u in uids], dtype=np.int64)
        return self.matrix[idx]


def build_item_features(
    train_parquet: Path,
    item_embeddings_parquet: Path,
    item_id_map: ItemIdMap,
    include_audio: bool,
) -> ItemFeatures:
    """Compute per-item scalar aggregates from train + merge with item metadata."""
    agg = (
        pl.scan_parquet(train_parquet)
        .group_by("item_id")
        .agg(
            pl.len().alias("pop_listen"),
            ((pl.col("played_ratio_pct") >= 50).cast(pl.Int64)).sum().alias("pop_listen_plus"),
            pl.col("played_ratio_pct").mean().alias("avg_played_ratio"),
            pl.col("uid").n_unique().alias("n_unique_users"),
            pl.col("is_organic").mean().alias("organic_ratio"),
            pl.col("track_length_seconds").mean().alias("avg_track_length"),
        )
        .collect()
    )

    meta = (
        pl.scan_parquet(item_embeddings_parquet)
        .select(
            "item_id",
            "popularity",
            pl.col("track_length_seconds" if False else "item_id").alias("item_id_alias"),
        )
        .drop("item_id_alias")
        .collect()
        if False
        else pl.scan_parquet(item_embeddings_parquet).select("item_id", "popularity").collect()
    )

    merged = agg.join(meta, on="item_id", how="left")

    raw_ids = merged["item_id"].to_numpy().astype(np.int64)
    mask_known = np.isin(raw_ids, item_id_map.dense_to_raw)
    merged = merged.filter(pl.Series(mask_known))
    raw_ids = merged["item_id"].to_numpy().astype(np.int64)
    dense_ids = item_id_map.to_dense(raw_ids)

    n_items = item_id_map.n_items
    pop_listen = np.zeros(n_items, dtype=np.float32)
    pop_listen_plus = np.zeros(n_items, dtype=np.float32)
    avg_played_ratio = np.zeros(n_items, dtype=np.float32)
    n_unique_users = np.zeros(n_items, dtype=np.float32)
    organic_ratio = np.zeros(n_items, dtype=np.float32)
    track_length = np.zeros(n_items, dtype=np.float32)

    pop_listen[dense_ids] = merged["pop_listen"].to_numpy().astype(np.float32)
    pop_listen_plus[dense_ids] = merged["pop_listen_plus"].to_numpy().astype(np.float32)
    avg_played_ratio[dense_ids] = merged["avg_played_ratio"].to_numpy().astype(np.float32)
    n_unique_users[dense_ids] = merged["n_unique_users"].to_numpy().astype(np.float32)
    organic_ratio[dense_ids] = merged["organic_ratio"].to_numpy().astype(np.float32)
    track_length[dense_ids] = merged["avg_track_length"].to_numpy().astype(np.float32)

    pop_listen_log = np.log1p(pop_listen).astype(np.float32)
    listen_plus_ratio = np.where(pop_listen > 0, pop_listen_plus / np.maximum(pop_listen, 1), 0.0).astype(np.float32)
    order = np.argsort(pop_listen, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    pop_rank_norm = (rank.astype(np.float32) / max(len(order) - 1, 1)).astype(np.float32)

    names = [
        "pop_listen",
        "pop_listen_log",
        "pop_listen_plus",
        "listen_plus_ratio",
        "avg_played_ratio",
        "n_unique_users",
        "organic_ratio",
        "track_length_seconds",
        "pop_rank_norm",
    ]
    stacks = [
        pop_listen,
        pop_listen_log,
        pop_listen_plus,
        listen_plus_ratio,
        avg_played_ratio,
        n_unique_users,
        organic_ratio,
        track_length,
        pop_rank_norm,
    ]
    matrix = np.stack(stacks, axis=-1).astype(np.float32)

    if include_audio:
        emb_df = pl.scan_parquet(item_embeddings_parquet).select("item_id", "normalized_embed").collect()
        raw_ids_emb = emb_df["item_id"].to_numpy().astype(np.int64)
        mask = np.isin(raw_ids_emb, item_id_map.dense_to_raw)
        raw_ids_emb = raw_ids_emb[mask]
        emb_list = [row for row, keep in zip(emb_df["normalized_embed"].to_list(), mask.tolist(), strict=True) if keep]
        emb_arr = np.asarray(emb_list, dtype=np.float32)
        dense_emb = item_id_map.to_dense(raw_ids_emb)
        d = emb_arr.shape[1]
        audio = np.zeros((n_items, d), dtype=np.float32)
        audio[dense_emb] = emb_arr
        matrix = np.concatenate([matrix, audio], axis=-1)
        names = names + [f"audio_{i}" for i in range(d)]

    return ItemFeatures(feature_names=names, matrix=matrix.astype(np.float32))


def build_user_features(
    train_parquet: Path,
    uids: np.ndarray,
) -> UserFeatures:
    """Compute scalar per-user aggregates on the train split."""
    uids = np.asarray(uids, dtype=np.int64)

    agg = (
        pl.scan_parquet(train_parquet)
        .group_by("uid")
        .agg(
            pl.len().alias("user_n_listens"),
            pl.col("item_id").n_unique().alias("user_n_unique_items"),
            pl.col("played_ratio_pct").mean().alias("user_avg_played_ratio"),
            ((pl.col("played_ratio_pct") >= 50).cast(pl.Int64)).mean().alias("user_listen_plus_ratio"),
            pl.col("is_organic").mean().alias("user_organic_ratio"),
            pl.col("track_length_seconds").mean().alias("user_avg_track_length"),
            (pl.col("timestamp") // 86400).n_unique().alias("user_n_active_days"),
        )
        .collect()
    )

    rows = {int(uid): row for row, uid in enumerate(uids)}
    uid_to_row = rows

    n = len(uids)
    n_listens = np.zeros(n, dtype=np.float32)
    n_unique = np.zeros(n, dtype=np.float32)
    avg_played = np.zeros(n, dtype=np.float32)
    lp_ratio = np.zeros(n, dtype=np.float32)
    org_ratio = np.zeros(n, dtype=np.float32)
    avg_tl = np.zeros(n, dtype=np.float32)
    n_days = np.zeros(n, dtype=np.float32)

    agg_uids = agg["uid"].to_numpy().astype(np.int64)
    mask = np.isin(agg_uids, uids)
    agg = agg.filter(pl.Series(mask))
    agg_uids = agg["uid"].to_numpy().astype(np.int64)

    rows_idx = np.asarray([uid_to_row[int(u)] for u in agg_uids], dtype=np.int64)
    n_listens[rows_idx] = agg["user_n_listens"].to_numpy().astype(np.float32)
    n_unique[rows_idx] = agg["user_n_unique_items"].to_numpy().astype(np.float32)
    avg_played[rows_idx] = agg["user_avg_played_ratio"].to_numpy().astype(np.float32)
    lp_ratio[rows_idx] = agg["user_listen_plus_ratio"].to_numpy().astype(np.float32)
    org_ratio[rows_idx] = agg["user_organic_ratio"].to_numpy().astype(np.float32)
    avg_tl[rows_idx] = agg["user_avg_track_length"].to_numpy().astype(np.float32)
    n_days[rows_idx] = agg["user_n_active_days"].to_numpy().astype(np.float32)

    n_listens_log = np.log1p(n_listens).astype(np.float32)

    if n_listens.size > 0:
        nz = n_listens[n_listens > 0]
        if nz.size > 0:
            qs = np.quantile(nz, [0.25, 0.5, 0.75])
        else:
            qs = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    else:
        qs = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    quartile = np.zeros(n, dtype=np.float32)
    quartile = quartile + (n_listens > qs[0]).astype(np.float32)
    quartile = quartile + (n_listens > qs[1]).astype(np.float32)
    quartile = quartile + (n_listens > qs[2]).astype(np.float32)

    names = [
        "user_n_listens",
        "user_n_listens_log",
        "user_n_unique_items",
        "user_avg_played_ratio",
        "user_listen_plus_ratio",
        "user_organic_ratio",
        "user_avg_track_length",
        "user_n_active_days",
        "user_history_quartile",
    ]
    matrix = np.stack(
        [
            n_listens,
            n_listens_log,
            n_unique,
            avg_played,
            lp_ratio,
            org_ratio,
            avg_tl,
            n_days,
            quartile,
        ],
        axis=-1,
    ).astype(np.float32)

    return UserFeatures(feature_names=names, matrix=matrix, uid_to_row=uid_to_row)


def load_codes_for_split(
    codes_dir: Path,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(uids, codes)`` for a split — shapes ``(n,)`` and ``(n, D)``."""
    codes = np.load(codes_dir / f"{split}_codes.npy").astype(np.int64)
    uids = np.load(codes_dir / f"{split}_user_ids.npy").astype(np.int64)
    assert codes.shape[0] == uids.shape[0]
    assert codes.ndim == 2
    return uids, codes


def build_codes_table(
    codes_dir: Path,
    all_uids: np.ndarray,
    variant: str,
    permute_seed: int,
) -> tuple[np.ndarray, int]:
    """Return a ``(n_all_users, D)`` matrix, aligned with ``all_uids`` order."""
    all_uids = np.asarray(all_uids, dtype=np.int64)

    splits = ("train", "val", "test")
    per_split: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in splits:
        uids, codes = load_codes_for_split(codes_dir, split)
        per_split[split] = (uids, codes)

    D = per_split["train"][1].shape[1]

    code_by_uid: dict[int, np.ndarray] = {}
    for split in ("train", "val", "test"):
        uids, codes = per_split[split]
        for uid, code in zip(uids.tolist(), codes, strict=True):
            if int(uid) not in code_by_uid:
                code_by_uid[int(uid)] = code

    matrix = np.zeros((len(all_uids), D), dtype=np.int64)
    missing = 0
    for i, uid in enumerate(all_uids.tolist()):
        if int(uid) in code_by_uid:
            matrix[i] = code_by_uid[int(uid)]
        else:
            missing += 1
    if missing:
        raise RuntimeError(f"{missing} uids missing codes in any split")

    if variant == "real":
        return matrix, D
    if variant == "permuted":
        rng = np.random.default_rng(permute_seed)
        perm = rng.permutation(matrix.shape[0])
        return matrix[perm].copy(), D
    if variant == "none":
        return np.zeros((len(all_uids), 1), dtype=np.int64), 1
    raise ValueError(f"Unknown code variant {variant!r}")
