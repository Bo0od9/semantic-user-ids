"""Evaluation loop for the CodeOnlyMF model."""

from __future__ import annotations

import gc

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import ItemIdMap
from ..metrics.metrics import calc_metrics, per_user_primary
from ..metrics.ranking import Embeddings, rank_items
from ..sasrec.eval_loop import EvalContext
from ..utils.seed import free_device_memory
from .collate import collate_codemf_eval
from .dataset import CodeMFEvalDataset
from .model import CodeOnlyMF


@torch.no_grad()
def infer_codemf_user_vectors(
    model: CodeOnlyMF,
    dataset: CodeMFEvalDataset,
    batch_size: int,
    device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray]:
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    use_cuda = dev.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_codemf_eval,
        shuffle=False,
        pin_memory=use_cuda,
    )
    model.eval()

    uid_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []

    for batch in loader:
        codes = batch["codes"].to(dev, non_blocking=use_cuda)
        z_u = model.user_vector(codes)
        uid_chunks.append(batch["uids"].numpy())
        z_chunks.append(z_u.detach().cpu().numpy())

    uids = np.concatenate(uid_chunks).astype(np.int64)
    vecs = np.concatenate(z_chunks, axis=0).astype(np.float32)
    assert np.all(uids[:-1] < uids[1:]), "user_ids from CodeMFEvalDataset must be sorted ASC"
    return uids, vecs


def evaluate_codemf_with_context(
    model: CodeOnlyMF,
    item_id_map: ItemIdMap,
    ctx: EvalContext,
    user_codes: dict[int, np.ndarray],
    *,
    batch_size: int,
    device: torch.device | str,
    metric_names: list[str],
    primary_k: int,
    show_progress: bool = False,
) -> dict[str, object]:
    ds = CodeMFEvalDataset(user_codes=user_codes, user_ids_filter=ctx.eval_users)
    uids, z = infer_codemf_user_vectors(
        model, ds, batch_size=batch_size, device=device
    )
    free_device_memory(device)

    z_t = torch.from_numpy(z)
    user_ids_t = torch.from_numpy(uids).to(dtype=torch.long)
    users_emb = Embeddings(ids=user_ids_t, embeddings=z_t)

    item_matrix = model.item_matrix().detach().cpu().numpy().astype(np.float32)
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
