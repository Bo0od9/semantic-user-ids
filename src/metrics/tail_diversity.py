"""Beyond-accuracy metrics: tail-recall, novelty, intra-list diversity, Gini."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from .metrics import create_target_mask
from .ranking import Ranked, Targets


def popularity_quantile_mask(
    popularity: np.ndarray,
    q_low: float = 0.0,
    q_high: float = 0.25,
) -> np.ndarray:
    """Boolean mask of items whose popularity falls in ``[q_low, q_high)``."""
    if not (0.0 <= q_low < q_high <= 1.0):
        raise ValueError(
            f"q_low/q_high must satisfy 0 <= q_low < q_high <= 1, got "
            f"{q_low}, {q_high}"
        )
    pop = np.asarray(popularity).astype(np.float64)
    n = pop.shape[0]
    order = np.argsort(pop, kind="stable")
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(n, dtype=np.float64)
    pct = (rank + 0.5) / float(n)
    return (pct >= q_low) & (pct < q_high)


def long_tail_recall_at_k(
    ranked: Ranked,
    targets: Targets,
    is_tail_item: np.ndarray | torch.Tensor,
    ks: Iterable[int],
    show_progress: bool = False,
) -> dict[int, float]:
    """Recall@K restricted to target items in the long-tail subset."""
    mask = create_target_mask(ranked, targets, show_progress=show_progress)
    if isinstance(is_tail_item, np.ndarray):
        tail = torch.from_numpy(is_tail_item.astype(np.bool_))
    else:
        tail = is_tail_item.bool()
    if tail.shape[0] != (ranked.num_item_ids or tail.shape[0]):
        pass
    tail_per_user = tail[ranked.item_ids]
    tail_mask = (mask.bool() & tail_per_user).to(torch.float32)
    target_lists = [items[tail[items].bool()] for items in targets.item_ids]
    n_tail_targets = torch.tensor(
        [t.shape[0] for t in target_lists], device=mask.device, dtype=torch.float32
    )
    n_tail_targets = torch.where(
        n_tail_targets == 0, torch.full_like(n_tail_targets, float("inf")), n_tail_targets
    )
    out: dict[int, float] = {}
    for k in ks:
        hits = tail_mask[:, :k].sum(dim=-1)
        denom = torch.clamp(n_tail_targets, max=float(k))
        per_user = hits / denom
        out[k] = float(per_user.mean().item())
    return out


def item_coverage_at_k(
    ranked: Ranked,
    ks: Iterable[int],
) -> dict[int, float]:
    """``|unique items recommended in top-K| / n_items``."""
    if ranked.num_item_ids is None:
        raise ValueError("ranked.num_item_ids must be set for coverage")
    out: dict[int, float] = {}
    for k in ks:
        unique_count = ranked.item_ids[:, :k].flatten().unique().shape[0]
        out[k] = float(unique_count) / float(ranked.num_item_ids)
    return out


def novelty_at_k(
    ranked: Ranked,
    popularity: np.ndarray | torch.Tensor,
    ks: Iterable[int],
) -> dict[int, float]:
    """``-mean log10(popularity[item] + 1)`` over top-K items, mean across users."""
    if isinstance(popularity, np.ndarray):
        pop = torch.from_numpy(popularity.astype(np.float64))
    else:
        pop = popularity.double()
    pop = pop.to(ranked.item_ids.device)
    novelty_per_item = -torch.log10(pop + 1.0).to(torch.float32)
    item_novelty = novelty_per_item[ranked.item_ids]
    out: dict[int, float] = {}
    for k in ks:
        per_user = item_novelty[:, :k].mean(dim=-1)
        out[k] = float(per_user.mean().item())
    return out


def intra_list_diversity_at_k(
    ranked: Ranked,
    item_embeddings: np.ndarray | torch.Tensor,
    ks: Iterable[int],
    *,
    eps: float = 1e-8,
) -> dict[int, float]:
    """Mean pairwise ``(1 − cos(i, j))`` over items in the top-K slate."""
    if isinstance(item_embeddings, np.ndarray):
        emb = torch.from_numpy(item_embeddings.astype(np.float32))
    else:
        emb = item_embeddings.float()
    emb = emb.to(ranked.item_ids.device)
    norms = emb.norm(dim=1, keepdim=True).clamp(min=eps)
    emb_n = emb / norms

    out: dict[int, float] = {}
    for k in ks:
        if k < 2:
            out[k] = 0.0
            continue
        idx = ranked.item_ids[:, :k]
        block = emb_n[idx]
        sim = torch.einsum("ukd,uld->ukl", block, block)
        triu = torch.triu_indices(k, k, offset=1, device=sim.device)
        pair_sim = sim[:, triu[0], triu[1]]
        diversity = 1.0 - pair_sim.mean(dim=-1)
        out[k] = float(diversity.mean().item())
    return out


def gini_at_k(
    ranked: Ranked,
    ks: Iterable[int],
) -> dict[int, float]:
    """Gini coefficient of the empirical recommendation distribution."""
    if ranked.num_item_ids is None:
        raise ValueError("ranked.num_item_ids must be set for gini")
    out: dict[int, float] = {}
    n_items = int(ranked.num_item_ids)
    for k in ks:
        flat = ranked.item_ids[:, :k].flatten()
        counts = torch.zeros(n_items, dtype=torch.float64, device=flat.device)
        counts.scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.float64))
        sorted_counts, _ = torch.sort(counts, descending=False)
        total = sorted_counts.sum().item()
        n = float(n_items)
        if total <= 0:
            out[k] = 0.0
            continue
        idx = torch.arange(1, n_items + 1, dtype=torch.float64, device=sorted_counts.device)
        cum = float((idx * sorted_counts).sum().item())
        gini = (2.0 * cum) / (n * total) - (n + 1.0) / n
        out[k] = float(gini)
    return out


__all__ = [
    "gini_at_k",
    "intra_list_diversity_at_k",
    "item_coverage_at_k",
    "long_tail_recall_at_k",
    "novelty_at_k",
    "popularity_quantile_mask",
]
