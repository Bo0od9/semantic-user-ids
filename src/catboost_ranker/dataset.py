"""Build pointwise (user, item, label) training frames for CatBoost."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from ..data import ItemIdMap


def build_training_frame(
    train_parquet: Path,
    item_id_map: ItemIdMap,
    n_positives: int,
    n_negatives: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(user_row_ids, item_dense_ids, labels)`` as numpy arrays."""
    rng = np.random.default_rng(seed)

    df = (
        pl.scan_parquet(train_parquet)
        .select("uid", "item_id")
        .collect()
    )
    uids = df["uid"].to_numpy().astype(np.int64)
    raw_items = df["item_id"].to_numpy().astype(np.int64)

    keep_mask = np.isin(raw_items, item_id_map.dense_to_raw)
    uids = uids[keep_mask]
    raw_items = raw_items[keep_mask]
    dense_items = item_id_map.to_dense(raw_items)

    n_all = uids.shape[0]
    if n_positives < n_all:
        idx = rng.choice(n_all, size=n_positives, replace=False)
        uids = uids[idx]
        dense_items = dense_items[idx]

    n_pos = uids.shape[0]
    n_items = item_id_map.n_items
    neg_items = rng.integers(0, n_items, size=n_pos * n_negatives, dtype=np.int64)
    neg_uids = np.repeat(uids, n_negatives)

    user_col = np.concatenate([uids, neg_uids], axis=0).astype(np.int64)
    item_col = np.concatenate([dense_items, neg_items], axis=0).astype(np.int64)
    labels = np.concatenate(
        [np.ones(n_pos, dtype=np.float32), np.zeros(n_pos * n_negatives, dtype=np.float32)],
        axis=0,
    )
    perm = rng.permutation(labels.shape[0])
    return user_col[perm], item_col[perm], labels[perm]


def assemble_feature_matrix(
    user_rows: np.ndarray,
    item_ids_dense: np.ndarray,
    user_feat_matrix: np.ndarray,
    item_feat_matrix: np.ndarray,
    user_codes_matrix: np.ndarray | None,
    uid_to_row: dict[int, int],
    interaction_features: np.ndarray | None = None,
    interaction_feature_names: list[str] | None = None,
) -> "pd.DataFrame":
    """Assemble the full ``(N, n_features)`` feature frame for CatBoost."""
    import pandas as pd

    u_idx = np.asarray([uid_to_row[int(u)] for u in user_rows], dtype=np.int64)
    u_feat = user_feat_matrix[u_idx].astype(np.float32)
    i_feat = item_feat_matrix[item_ids_dense].astype(np.float32)

    frames: list[pd.DataFrame] = []
    frames.append(
        pd.DataFrame(
            u_feat,
            columns=[f"u_{k}" for k in range(u_feat.shape[1])],
        )
    )
    frames.append(
        pd.DataFrame(
            i_feat,
            columns=[f"i_{k}" for k in range(i_feat.shape[1])],
        )
    )
    if interaction_features is not None and interaction_features.shape[1] > 0:
        names = interaction_feature_names or [
            f"x_{k}" for k in range(interaction_features.shape[1])
        ]
        assert len(names) == interaction_features.shape[1]
        frames.append(
            pd.DataFrame(
                interaction_features.astype(np.float32),
                columns=names,
            )
        )
    if user_codes_matrix is not None:
        code_arr = user_codes_matrix[u_idx].astype(np.int64)
        frames.append(
            pd.DataFrame(
                code_arr,
                columns=[f"code_{k}" for k in range(code_arr.shape[1])],
            )
        )
    return pd.concat(frames, axis=1)
