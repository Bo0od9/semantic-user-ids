"""Evaluation loop for the FusionModel."""

from __future__ import annotations

import gc
from typing import Literal

import numpy as np
import torch

from ..data.dataset import ItemIdMap
from ..metrics.metrics import calc_metrics, per_user_primary
from ..metrics.ranking import Embeddings, rank_items
from ..sasrec.eval_loop import EvalContext
from ..sasrec.extract import extract_item_matrix
from ..utils.seed import free_device_memory
from .dataset import FusionEvalDataset
from .extract import infer_fused_user_vectors
from .model import FusionModel


def evaluate_fusion_with_context(
    model: FusionModel,
    item_id_map: ItemIdMap,
    ctx: EvalContext,
    user_codes: dict[int, np.ndarray],
    *,
    max_seq_len: int,
    batch_size: int,
    device: torch.device | str,
    metric_names: list[str],
    primary_k: int,
    pooling: Literal["last", "mean"] = "last",
    show_progress: bool = False,
) -> dict[str, object]:
    """Evaluate fusion model with pre-loaded SASRec ``EvalContext`` + per-user codes."""
    ds = FusionEvalDataset(
        prefix_sequences=ctx.prefix_sequences,
        user_codes=user_codes,
        max_seq_len=max_seq_len,
        user_ids_filter=ctx.eval_users,
    )
    uids, z = infer_fused_user_vectors(
        model, ds, batch_size=batch_size, device=device, pooling=pooling
    )
    free_device_memory(device)

    z_t = torch.from_numpy(z)
    user_ids_t = torch.from_numpy(uids).to(dtype=torch.long)
    users_emb = Embeddings(ids=user_ids_t, embeddings=z_t)

    item_matrix = extract_item_matrix(model.sasrec, device=device)
    free_device_memory(device)
    item_matrix_t = torch.from_numpy(item_matrix)
    item_ids_dense = torch.arange(item_id_map.n_items, dtype=torch.long)
    items_emb = Embeddings(ids=item_ids_dense, embeddings=item_matrix_t)

    max_k = max(int(m.split("@")[1]) for m in metric_names)
    ranked = rank_items(users_emb, items_emb, num_items=max_k, show_progress=show_progress)

    metrics = calc_metrics(ranked, ctx.targets, metric_names, show_progress=show_progress)
    pu = per_user_primary(ranked, ctx.targets, k=primary_k, show_progress=False)

    out = {
        "metrics": metrics,
        "per_user": {
            "user_ids": pu["user_ids"].numpy().astype(np.int64),
            "recall": pu["recall"].numpy().astype(np.float32),
            "ndcg": pu["ndcg"].numpy().astype(np.float32),
        },
    }

    del ranked, users_emb, items_emb, item_matrix_t, z_t, item_matrix
    gc.collect()
    free_device_memory(device)
    return out
