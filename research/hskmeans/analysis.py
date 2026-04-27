"""Extra diagnostics for semantic-prefix tree tokenizers."""

from __future__ import annotations

from typing import Any

import numpy as np


def _cosine_topk(x: np.ndarray, k: int) -> np.ndarray:
    n = x.shape[0]
    assert k + 1 <= n, f"k+1={k + 1} > n={n}"
    x = x.astype(np.float32, copy=False)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    xn = x / np.maximum(norm, 1.0e-12)
    sims = xn @ xn.T
    np.fill_diagonal(sims, -np.inf)
    return np.argpartition(-sims, kth=k - 1, axis=1)[:, :k].astype(np.int64)


def prefix_neighbor_capture(
    z: np.ndarray,
    codes: np.ndarray,
    neighbor_ks: list[int] | tuple[int, ...] = (10, 50),
) -> list[dict[str, Any]]:
    """How much of the true cosine-neighborhood is captured by same-prefix groups."""
    z_np = np.asarray(z)
    codes_np = np.asarray(codes).astype(np.int64)
    assert z_np.ndim == 2
    assert codes_np.ndim == 2 and codes_np.shape[0] == z_np.shape[0]
    n, D = codes_np.shape
    if n <= 1:
        return []

    rows: list[dict[str, Any]] = []
    topk_by_k = {
        int(k): _cosine_topk(z_np, int(k)) for k in neighbor_ks if n > int(k)
    }
    if not topk_by_k:
        return rows

    for prefix_k in range(1, D + 1):
        keys = [tuple(int(x) for x in row) for row in codes_np[:, :prefix_k]]
        groups: dict[tuple[int, ...], list[int]] = {}
        for idx, key in enumerate(keys):
            groups.setdefault(key, []).append(idx)

        group_sets = {key: set(vals) for key, vals in groups.items()}
        same_sizes = np.array([len(groups[key]) - 1 for key in keys], dtype=np.float64)
        singleton_row_rate = float((same_sizes == 0).mean())
        mean_group_size = float((same_sizes + 1).mean())

        for neigh_k, topk in topk_by_k.items():
            recalls = np.zeros(n, dtype=np.float64)
            expected = np.zeros(n, dtype=np.float64)
            for i, key in enumerate(keys):
                group = group_sets[key]
                recalls[i] = len(group.intersection(topk[i].tolist())) / neigh_k
                expected[i] = same_sizes[i] / max(n - 1, 1)
            random_expected = float(expected.mean())
            mean_recall = float(recalls.mean())
            rows.append(
                {
                    "prefix_k": int(prefix_k),
                    "neighbor_k": int(neigh_k),
                    "mean_recall_at_k": mean_recall,
                    "random_expected_at_k": random_expected,
                    "lift": mean_recall / max(random_expected, 1.0e-12),
                    "mean_group_size": mean_group_size,
                    "singleton_row_rate": singleton_row_rate,
                    "n_groups": int(len(groups)),
                }
            )
    return rows
