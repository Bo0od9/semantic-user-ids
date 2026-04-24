"""Weak-model eval: builds user / item embeddings and calls rank_items,"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.dataset import ItemIdMap
from ..metrics.metrics import calc_metrics, per_user_primary
from ..metrics.ranking import Embeddings, rank_items
from ..sasrec.eval_loop import EvalContext
from ..utils.seed import free_device_memory
from .dataset import WeakEvalDataset, collate_weak_eval
from .models import (
    BPRMFModel,
    FPMCModel,
    MLPRankerModel,
    NeuMFModel,
    SASRecGatedPrefixModel,
    TwoTowerModel,
)


@torch.no_grad()
def _dot_product_user_vectors(
    model: nn.Module,
    dataset: WeakEvalDataset,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset, batch_size=batch_size, collate_fn=collate_weak_eval, shuffle=False
    )
    model.eval()
    uid_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []

    for batch in loader:
        items = batch["items"].to(device)
        lengths = batch["lengths"].to(device)
        user_idx = batch["user_idx"].to(device)
        codes = batch["codes"].to(device)

        if isinstance(model, (BPRMFModel, TwoTowerModel, MLPRankerModel)):
            z = model.user_vec_for_eval(items, lengths, user_idx, codes) \
                if hasattr(model, "user_vec_for_eval") else model.user_vec(user_idx, codes)
        elif isinstance(model, FPMCModel):
            z = model.user_vec_for_eval(items, lengths, user_idx, codes)
        elif isinstance(model, SASRecGatedPrefixModel):
            hidden, mask = model(items, lengths, user_idx, codes)
            B = hidden.shape[0]
            last_idx = (lengths - 1).clamp(min=0)
            batch_idx = torch.arange(B, device=hidden.device)
            z = hidden[batch_idx, last_idx]
        else:
            raise TypeError(f"Unexpected model type {type(model).__name__}")

        uid_chunks.append(batch["uids"].numpy())
        z_chunks.append(z.detach().cpu().numpy())

    uids = np.concatenate(uid_chunks).astype(np.int64)
    vecs = np.concatenate(z_chunks, axis=0).astype(np.float32)
    return uids, vecs


@torch.no_grad()
def _neumf_ranked(
    model: NeuMFModel,
    dataset: WeakEvalDataset,
    batch_size: int,
    device: torch.device,
    top_k: int,
    item_chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(user_ids (N,), top_k_items (N, top_k))`` via batched MLP."""
    loader = DataLoader(
        dataset, batch_size=batch_size, collate_fn=collate_weak_eval, shuffle=False
    )
    model.eval()
    all_uids: list[np.ndarray] = []
    all_top_items: list[torch.Tensor] = []
    n_items = int(model.n_items)

    for batch in loader:
        user_idx = batch["user_idx"].to(device)
        codes = batch["codes"].to(device)
        B = user_idx.shape[0]

        running_scores = torch.full((B, top_k), float("-inf"), device=device)
        running_items = torch.zeros((B, top_k), dtype=torch.long, device=device)

        for start in range(0, n_items, item_chunk):
            end = min(start + item_chunk, n_items)
            chunk_ids = torch.arange(start, end, dtype=torch.long, device=device)
            chunk_ids_b = chunk_ids.unsqueeze(0).expand(B, -1)
            logits = model.score(user_idx, chunk_ids_b, codes)
            combined = torch.cat([running_scores, logits], dim=-1)
            combined_items = torch.cat([running_items, chunk_ids_b], dim=-1)
            top = torch.topk(combined, k=top_k, dim=-1)
            running_scores = top.values
            running_items = torch.gather(combined_items, 1, top.indices)

        all_uids.append(batch["uids"].numpy())
        all_top_items.append(running_items.detach().cpu())

    uids = torch.from_numpy(np.concatenate(all_uids).astype(np.int64))
    tops = torch.cat(all_top_items, dim=0)
    return uids, tops


def evaluate_weak(
    model: nn.Module,
    item_id_map: ItemIdMap,
    ctx: EvalContext,
    user_codes: dict[int, np.ndarray],
    user_id_map: dict[int, int],
    *,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
    metric_names: list[str],
    primary_k: int,
    show_progress: bool = False,
) -> dict[str, Any]:
    ds = WeakEvalDataset(
        prefix_sequences=ctx.prefix_sequences,
        user_codes=user_codes,
        user_id_map=user_id_map,
        max_seq_len=max_seq_len,
        user_ids_filter=ctx.eval_users,
    )

    max_k = max(int(m.split("@")[1]) for m in metric_names)

    if isinstance(model, NeuMFModel):
        uids_t, tops_t = _neumf_ranked(
            model, ds, batch_size=batch_size, device=device, top_k=max_k
        )
        from ..metrics.ranking import Ranked
        ranked = Ranked(
            user_ids=uids_t,
            item_ids=tops_t,
            num_item_ids=int(item_id_map.n_items),
        )
    else:
        uids, z = _dot_product_user_vectors(model, ds, batch_size, device)
        free_device_memory(device)
        z_t = torch.from_numpy(z)
        user_ids_t = torch.from_numpy(uids).to(dtype=torch.long)
        users_emb = Embeddings(ids=user_ids_t, embeddings=z_t)

        with torch.no_grad():
            item_matrix_t = model.item_matrix().detach().cpu()
        items_emb = Embeddings(
            ids=torch.arange(item_id_map.n_items, dtype=torch.long),
            embeddings=item_matrix_t,
        )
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
    del ranked
    gc.collect()
    free_device_memory(device)
    return out
