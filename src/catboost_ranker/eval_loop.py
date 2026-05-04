"""Full all-item ranking eval for CatBoost pointwise ranker."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from catboost import CatBoostClassifier
from tqdm import tqdm

from ..data import ItemIdMap, build_targets
from ..metrics.metrics import calc_metrics
from ..metrics.ranking import Ranked, Targets


if TYPE_CHECKING:
    from .interactions import InteractionFeatureBuilder


def _score_user_block(
    model: CatBoostClassifier,
    user_rows: np.ndarray,
    user_codes: np.ndarray,
    item_matrix: np.ndarray,
    K: int,
    user_block_global_ids: np.ndarray | None = None,
    interaction_builder: "InteractionFeatureBuilder | None" = None,
    candidates_block: np.ndarray | None = None,
    split: Literal["train", "val", "test"] = "test",
) -> tuple[np.ndarray, np.ndarray]:
    """Score all items for each user in the block; return ``(top_ids, top_scores)``."""
    B = user_rows.shape[0]
    n_items = item_matrix.shape[0]
    rerank_mode = candidates_block is not None
    if rerank_mode:
        N = int(candidates_block.shape[1])
        if K > N:
            K = N
    else:
        N = n_items

    d_user = user_rows.shape[1]
    d_item = item_matrix.shape[1]
    d_code = user_codes.shape[1] if user_codes is not None else 0

    import pandas as pd

    user_block = np.repeat(user_rows, N, axis=0).astype(np.float32)
    if rerank_mode:
        item_block = item_matrix[candidates_block.reshape(-1)].astype(np.float32)
    else:
        item_block = np.broadcast_to(
            item_matrix, (B, n_items, d_item)
        ).reshape(B * n_items, d_item).astype(np.float32)
    frames: list[pd.DataFrame] = [
        pd.DataFrame(user_block, columns=[f"u_{k}" for k in range(d_user)]),
        pd.DataFrame(item_block, columns=[f"i_{k}" for k in range(d_item)]),
    ]
    if interaction_builder is not None and len(interaction_builder.active_features) > 0:
        assert user_block_global_ids is not None
        if rerank_mode:
            u_flat = np.repeat(user_block_global_ids, N).astype(np.int64)
            i_flat = candidates_block.reshape(-1).astype(np.int64)
            x_block = interaction_builder.compute_for_pairs(
                u_flat, i_flat, split=split
            )
        else:
            x_block_3d = interaction_builder.compute_for_user_block(
                user_block_global_ids, split=split,
            )
            x_block = x_block_3d.reshape(B * n_items, x_block_3d.shape[2])
        df_x = pd.DataFrame(
            x_block.astype(np.float32),
            columns=interaction_builder.feature_names,
        )
        from .interactions import CATEGORICAL_FEATURES  # noqa: WPS433
        for f in interaction_builder.active_features:
            if f in CATEGORICAL_FEATURES:
                df_x[f"x_{f}"] = df_x[f"x_{f}"].astype(np.int64)
        frames.append(df_x)
    if d_code > 0:
        code_block = np.repeat(user_codes, N, axis=0).astype(np.int64)
        frames.append(pd.DataFrame(code_block, columns=[f"code_{k}" for k in range(d_code)]))
    buf = pd.concat(frames, axis=1)

    probs = model.predict_proba(buf)[:, 1].astype(np.float32).reshape(B, N)

    out_ids = np.empty((B, K), dtype=np.int64)
    out_scores = np.empty((B, K), dtype=np.float32)
    for b in range(B):
        if rerank_mode:
            cand = candidates_block[b]
            order_id = np.argsort(cand, kind="stable")
            scores_by_id = probs[b, order_id]
            cand_by_id = cand[order_id]
            order_score = np.argsort(-scores_by_id, kind="stable")
            top = order_score[:K]
            out_ids[b] = cand_by_id[top]
            out_scores[b] = scores_by_id[top]
        else:
            sort_idx = np.argsort(-probs[b], kind="stable")
            top = sort_idx[:K]
            out_ids[b] = top
            out_scores[b] = probs[b, top]
    return out_ids, out_scores


def evaluate_catboost_ranker(
    model: CatBoostClassifier,
    item_feat_matrix: np.ndarray,
    user_feat_matrix: np.ndarray,
    user_codes_matrix: np.ndarray | None,
    uid_to_row: dict[int, int],
    test_uids: np.ndarray,
    item_id_map: ItemIdMap,
    train_parquet_split_set: str,
    metrics_list: list[str],
    batch_size: int,
    K_for_ranking: int,
    interaction_builder: "InteractionFeatureBuilder | None" = None,
    candidates_per_user: np.ndarray | None = None,
    split: Literal["train", "val", "test"] = "test",
) -> tuple[dict[str, dict[int, float]], Ranked, Targets]:
    """Run full all-item ranking, compute metrics, return them + raw Ranked."""
    test_uids = np.asarray(test_uids, dtype=np.int64)

    u_idx = np.asarray([uid_to_row[int(u)] for u in test_uids], dtype=np.int64)
    user_rows = user_feat_matrix[u_idx]
    user_codes = user_codes_matrix[u_idx] if user_codes_matrix is not None else np.zeros((len(u_idx), 0), dtype=np.int64)

    n_users = test_uids.shape[0]
    if candidates_per_user is not None:
        candidates_per_user = np.asarray(candidates_per_user, dtype=np.int64)
        if candidates_per_user.shape[0] != n_users:
            raise ValueError(
                f"candidates_per_user has {candidates_per_user.shape[0]} rows "
                f"but test_uids has {n_users}; rows must align."
            )
        K_eff = min(K_for_ranking, int(candidates_per_user.shape[1]))
    else:
        K_eff = K_for_ranking
    ids_all = np.empty((n_users, K_eff), dtype=np.int64)
    scores_all = np.empty((n_users, K_eff), dtype=np.float32)

    iterator = range(0, n_users, batch_size)
    for s in tqdm(iterator, desc="Ranking users"):
        e = min(s + batch_size, n_users)
        cand_block = candidates_per_user[s:e] if candidates_per_user is not None else None
        ids_block, scores_block = _score_user_block(
            model=model,
            user_rows=user_rows[s:e],
            user_codes=user_codes[s:e] if user_codes is not None else None,
            item_matrix=item_feat_matrix,
            K=K_eff,
            user_block_global_ids=u_idx[s:e] if interaction_builder is not None else None,
            interaction_builder=interaction_builder,
            candidates_block=cand_block,
            split=split,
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

    targets = build_targets(train_parquet_split_set, "test", item_id_map, device=device)

    eval_users_set = set(test_uids_sorted.tolist())
    keep_mask = torch.tensor(
        [int(u) in eval_users_set for u in targets.user_ids.cpu().numpy().tolist()],
        dtype=torch.bool,
    )
    if not bool(keep_mask.all().item()):
        targets = Targets(
            user_ids=targets.user_ids[keep_mask],
            item_ids=[t for t, k in zip(targets.item_ids, keep_mask.tolist(), strict=True) if k],
        )

    metrics = calc_metrics(ranked, targets, metrics_list, show_progress=False)
    return metrics, ranked, targets


def save_per_user(
    path: Path,
    ranked: Ranked,
    targets: Targets,
    k: int = 10,
) -> None:
    """Save per-user Recall@k / NDCG@k for later significance testing."""
    from ..metrics.metrics import per_user_primary

    out = per_user_primary(ranked, targets, k=k)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        user_ids=out["user_ids"].cpu().numpy(),
        recall=out["recall"].cpu().numpy(),
        ndcg=out["ndcg"].cpu().numpy(),
    )
