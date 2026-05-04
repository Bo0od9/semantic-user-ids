"""Rerank-mode eval-loop for the listwise / pairwise CatBoost ranker."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from catboost import CatBoost
from tqdm import tqdm

from ..data import ItemIdMap, build_targets
from ..metrics.metrics import calc_metrics
from ..metrics.ranking import Ranked, Targets

if TYPE_CHECKING:
    from .interactions import InteractionFeatureBuilder


def _score_user_block_listwise(
    model: CatBoost,
    user_rows: np.ndarray,
    item_matrix: np.ndarray,
    candidates_block: np.ndarray,
    K: int,
    user_block_global_ids: np.ndarray,
    interaction_builder: "InteractionFeatureBuilder",
) -> tuple[np.ndarray, np.ndarray]:
    """Score the rerank pool for one user block, return top-K (ids, scores)."""
    B, M = candidates_block.shape
    K = min(K, M)
    d_user = user_rows.shape[1]
    d_item = item_matrix.shape[1]

    user_block = np.repeat(user_rows, M, axis=0).astype(np.float32)
    item_block = item_matrix[candidates_block.reshape(-1)].astype(np.float32)

    frames: list[pd.DataFrame] = [
        pd.DataFrame(user_block, columns=[f"u_{k}" for k in range(d_user)]),
        pd.DataFrame(item_block, columns=[f"i_{k}" for k in range(d_item)]),
    ]
    if len(interaction_builder.active_features) > 0:
        u_flat = np.repeat(user_block_global_ids, M).astype(np.int64)
        i_flat = candidates_block.reshape(-1).astype(np.int64)
        x_block = interaction_builder.compute_for_pairs(
            u_flat, i_flat, split="test",
        )
        df_x = pd.DataFrame(
            x_block.astype(np.float32),
            columns=interaction_builder.feature_names,
        )
        from .interactions import CATEGORICAL_FEATURES  # noqa: WPS433
        for f in interaction_builder.active_features:
            if f in CATEGORICAL_FEATURES:
                df_x[f"x_{f}"] = df_x[f"x_{f}"].astype(np.int64)
        frames.append(df_x)
    buf = pd.concat(frames, axis=1)

    raw = model.predict(buf).astype(np.float32).reshape(B, M)

    out_ids = np.empty((B, K), dtype=np.int64)
    out_scores = np.empty((B, K), dtype=np.float32)
    for b in range(B):
        cand = candidates_block[b]
        order_id = np.argsort(cand, kind="stable")
        scores_by_id = raw[b, order_id]
        cand_by_id = cand[order_id]
        order_score = np.argsort(-scores_by_id, kind="stable")
        top = order_score[:K]
        out_ids[b] = cand_by_id[top]
        out_scores[b] = scores_by_id[top]
    return out_ids, out_scores


def evaluate_listwise_rerank(
    model: CatBoost,
    item_feat_matrix: np.ndarray,
    user_feat_matrix: np.ndarray,
    uid_to_row: dict[int, int],
    test_uids: np.ndarray,
    candidates_per_user: np.ndarray,
    item_id_map: ItemIdMap,
    train_parquet_split_set: str,
    metrics_list: list[str],
    batch_size: int,
    K_for_ranking: int,
    interaction_builder: "InteractionFeatureBuilder",
) -> tuple[dict[str, dict[int, float]], Ranked, Targets]:
    """Run rerank evaluation for a listwise CatBoost model."""
    test_uids = np.asarray(test_uids, dtype=np.int64)
    candidates_per_user = np.asarray(candidates_per_user, dtype=np.int64)
    if candidates_per_user.shape[0] != test_uids.shape[0]:
        raise ValueError(
            f"candidates_per_user has {candidates_per_user.shape[0]} rows "
            f"but test_uids has {test_uids.shape[0]}; rows must align."
        )

    u_idx = np.asarray([uid_to_row[int(u)] for u in test_uids], dtype=np.int64)
    user_rows = user_feat_matrix[u_idx]

    n_users = test_uids.shape[0]
    K_eff = min(K_for_ranking, int(candidates_per_user.shape[1]))
    ids_all = np.empty((n_users, K_eff), dtype=np.int64)
    scores_all = np.empty((n_users, K_eff), dtype=np.float32)

    iterator = range(0, n_users, batch_size)
    for s in tqdm(iterator, desc="Listwise rerank"):
        e = min(s + batch_size, n_users)
        ids_block, scores_block = _score_user_block_listwise(
            model=model,
            user_rows=user_rows[s:e],
            item_matrix=item_feat_matrix,
            candidates_block=candidates_per_user[s:e],
            K=K_eff,
            user_block_global_ids=u_idx[s:e],
            interaction_builder=interaction_builder,
        )
        ids_all[s:e] = ids_block
        scores_all[s:e] = scores_block

    order = np.argsort(test_uids, kind="stable")
    test_uids_sorted = test_uids[order]
    ids_sorted = ids_all[order]
    scores_sorted = scores_all[order]

    device = torch.device("cpu")
    ranked = Ranked(
        user_ids=torch.from_numpy(test_uids_sorted),
        item_ids=torch.from_numpy(ids_sorted),
        scores=torch.from_numpy(scores_sorted),
        num_item_ids=item_id_map.n_items,
    )
    targets = build_targets(
        train_parquet_split_set, "test", item_id_map, device=device
    )
    eval_users_set = set(test_uids_sorted.tolist())
    keep_mask = torch.tensor(
        [int(u) in eval_users_set for u in targets.user_ids.cpu().numpy().tolist()],
        dtype=torch.bool,
    )
    if not bool(keep_mask.all().item()):
        targets = Targets(
            user_ids=targets.user_ids[keep_mask],
            item_ids=[
                t for t, k in zip(targets.item_ids, keep_mask.tolist(), strict=True) if k
            ],
        )

    metrics = calc_metrics(ranked, targets, metrics_list, show_progress=False)
    return metrics, ranked, targets


__all__ = ["evaluate_listwise_rerank"]
