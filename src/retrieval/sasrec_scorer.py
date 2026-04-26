"""Reusable SASRec rerank scorer for candidate generation pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np


def load_sasrec_artifacts(
    run_dir: Path,
    split: Literal["train", "val", "test"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``z_users``, ``item_matrix`` and ``user_ids`` for a SASRec run."""
    z_users = np.load(run_dir / f"{split}_vecs.npy").astype(np.float32)
    item_matrix = np.load(run_dir / "item_matrix.npy").astype(np.float32)
    user_ids = np.load(run_dir / f"{split}_user_ids.npy").astype(np.int64)
    return z_users, item_matrix, user_ids


def score_candidates(
    candidates: np.ndarray,
    z_users: np.ndarray,
    item_matrix: np.ndarray,
    top_k: int = 100,
    *,
    batch: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Inner-product score of each candidate, return top-K per user."""
    n_q, M = candidates.shape
    K = min(top_k, M)
    out_items = np.zeros((n_q, K), dtype=np.int64)
    out_scores = np.zeros((n_q, K), dtype=np.float32)
    for s in range(0, n_q, batch):
        e = min(s + batch, n_q)
        z_b = z_users[s:e]
        cands_b = candidates[s:e]
        item_emb = item_matrix[cands_b]
        scores = np.einsum("bd,bmd->bm", z_b, item_emb).astype(np.float64)
        primary = np.argsort(cands_b, axis=1, kind="stable")
        ordered_by_id_scores = np.take_along_axis(scores, primary, axis=1)
        ordered_by_id_items = np.take_along_axis(cands_b, primary, axis=1)
        secondary = np.argsort(-ordered_by_id_scores, axis=1, kind="stable")
        sorted_scores = np.take_along_axis(ordered_by_id_scores, secondary, axis=1)
        sorted_items = np.take_along_axis(ordered_by_id_items, secondary, axis=1)
        out_items[s:e] = sorted_items[:, :K].astype(np.int64)
        out_scores[s:e] = sorted_scores[:, :K].astype(np.float32)
    return out_items, out_scores


def score_full_catalog(
    z_users: np.ndarray,
    item_matrix: np.ndarray,
    top_k: int = 100,
    *,
    batch_size: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-K full-catalog ranking via batched matmul."""
    n_q = z_users.shape[0]
    n_items = item_matrix.shape[0]
    K = min(top_k, n_items)
    out_items = np.zeros((n_q, K), dtype=np.int64)
    out_scores = np.zeros((n_q, K), dtype=np.float32)
    item_ids = np.arange(n_items, dtype=np.int64)
    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        scores = (z_users[s:e] @ item_matrix.T).astype(np.float64)
        order = np.argsort(-scores, axis=1, kind="stable")
        topk = order[:, :K]
        out_items[s:e] = item_ids[topk].astype(np.int64)
        out_scores[s:e] = np.take_along_axis(scores, topk, axis=1)[:, :K].astype(np.float32)
    return out_items, out_scores


__all__ = [
    "load_sasrec_artifacts",
    "score_candidates",
    "score_full_catalog",
]
