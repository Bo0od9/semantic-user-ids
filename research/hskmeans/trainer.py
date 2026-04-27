"""Fitting for hierarchical spherical k-means user semantic IDs."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans

from src.rqvae.analysis import code_collision_stats, prefix_stats, reconstruction_stats

from .model import HSKMeansQuantizer

logger = logging.getLogger(__name__)


@dataclass
class HSKMeansTrainerConfig:
    seed: int = 42
    n_init: int = 5
    max_iter: int = 100
    min_cluster_size: int = 5
    log_every_level: bool = True


@dataclass
class HSKMeansFitResult:
    train_recon_mse: float
    train_mean_cos: float
    branching: list[int]
    nodes_per_level: list[int]
    effective_branching_per_level: list[float]
    leaf_vocab_size: int
    code_vocab_size: int
    min_cluster_size: int
    n_train: int
    D: int


@dataclass
class _Node:
    indices: np.ndarray
    parent_id: int


def _normalize_rows_np(x: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def _mean_centroid(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=0).astype(np.float32)


def _spherical_centroid(x_unit: np.ndarray) -> np.ndarray:
    c = x_unit.mean(axis=0, keepdims=True)
    return _normalize_rows_np(c)[0].astype(np.float32)


def _remap_labels(labels: np.ndarray) -> tuple[np.ndarray, list[int]]:
    active = sorted(int(x) for x in np.unique(labels))
    mapping = {old: new for new, old in enumerate(active)}
    remapped = np.array([mapping[int(x)] for x in labels], dtype=np.int64)
    return remapped, active


def _merge_tiny_clusters(
    x_unit: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    min_cluster_size: int,
) -> np.ndarray:
    """Merge clusters smaller than ``min_cluster_size`` into nearest large ones."""
    labels = labels.astype(np.int64, copy=True)
    if min_cluster_size <= 1:
        return labels

    counts = np.bincount(labels, minlength=centers.shape[0])
    tiny = np.where((counts > 0) & (counts < min_cluster_size))[0]
    if tiny.size == 0:
        return labels

    large = np.where(counts >= min_cluster_size)[0]
    for src in tiny.tolist():
        src_mask = labels == int(src)
        if not np.any(src_mask):
            continue
        if large.size:
            targets = large
        else:
            nonempty = np.where(counts > 0)[0]
            targets = nonempty[nonempty != int(src)]
            if targets.size == 0:
                continue
        sims = x_unit[src_mask] @ centers[targets].T
        dst = targets[sims.argmax(axis=1)]
        labels[src_mask] = dst

        counts = np.bincount(labels, minlength=centers.shape[0])
        large = np.where(counts >= min_cluster_size)[0]

    return labels


def _split_node(
    x_unit: np.ndarray,
    node_indices: np.ndarray,
    max_children: int,
    cfg: HSKMeansTrainerConfig,
    seed: int,
) -> list[np.ndarray]:
    """Split one parent node into child index arrays."""
    n = int(node_indices.shape[0])
    if n == 0:
        return []
    if max_children <= 1:
        return [node_indices]

    min_size = max(1, int(cfg.min_cluster_size))
    k_eff = min(int(max_children), n // min_size)
    if k_eff < 2:
        return [node_indices]

    x_node = x_unit[node_indices]
    km = KMeans(
        n_clusters=k_eff,
        init="k-means++",
        n_init=int(cfg.n_init),
        max_iter=int(cfg.max_iter),
        random_state=int(seed),
        algorithm="lloyd",
    )
    km.fit(x_node)
    centers = _normalize_rows_np(km.cluster_centers_.astype(np.float64))
    labels = _merge_tiny_clusters(
        x_node,
        km.labels_.astype(np.int64),
        centers,
        min_cluster_size=min_size,
    )
    labels, _active = _remap_labels(labels)

    groups: list[np.ndarray] = []
    for child_id in range(int(labels.max()) + 1):
        local = np.where(labels == child_id)[0]
        if local.size:
            groups.append(node_indices[local])
    groups.sort(key=lambda g: tuple(float(v) for v in _spherical_centroid(x_unit[g])))
    return groups


def fit_hskmeans(
    model: HSKMeansQuantizer,
    X_train: np.ndarray,
    cfg: HSKMeansTrainerConfig,
) -> HSKMeansFitResult:
    """Fit a top-down spherical k-means tree on train vectors only."""
    X = np.ascontiguousarray(X_train.astype(np.float32, copy=False))
    assert X.ndim == 2, f"X_train must be 2-D, got {X.shape}"
    n, d = X.shape
    assert d == model.d, f"X.shape[1]={d} != model.d={model.d}"
    X_unit = _normalize_rows_np(X.astype(np.float64, copy=False))

    current_nodes = [_Node(indices=np.arange(n, dtype=np.int64), parent_id=-1)]
    assign_centroids: list[torch.Tensor] = []
    recon_centroids: list[torch.Tensor] = []
    child_offsets: list[torch.Tensor] = []
    nodes_per_level: list[int] = []
    effective_branching: list[float] = []
    train_codes = np.zeros((n, model.D), dtype=np.int64)

    for level, max_children in enumerate(model.branching):
        next_nodes: list[_Node] = []
        ac_level: list[np.ndarray] = []
        rc_level: list[np.ndarray] = []
        offsets = [0]
        child_counts: list[int] = []

        for parent_id, node in enumerate(current_nodes):
            groups = _split_node(
                x_unit=X_unit,
                node_indices=node.indices,
                max_children=max_children,
                cfg=cfg,
                seed=int(cfg.seed) + 1009 * level + parent_id,
            )
            if not groups:
                groups = [node.indices]

            child_counts.append(len(groups))
            for group in groups:
                child_global_id = len(next_nodes)
                train_codes[group, level] = child_global_id
                ac_level.append(_spherical_centroid(X_unit[group]))
                rc_level.append(_mean_centroid(X[group]))
                next_nodes.append(_Node(indices=group, parent_id=parent_id))
            offsets.append(len(next_nodes))

        ac = torch.from_numpy(np.stack(ac_level, axis=0).astype(np.float32))
        rc = torch.from_numpy(np.stack(rc_level, axis=0).astype(np.float32))
        off = torch.tensor(offsets, dtype=torch.long)

        assign_centroids.append(ac)
        recon_centroids.append(rc)
        child_offsets.append(off)
        nodes_per_level.append(int(ac.shape[0]))
        effective_branching.append(float(np.mean(child_counts)) if child_counts else 0.0)
        current_nodes = next_nodes

        if cfg.log_every_level:
            sizes = np.array([len(node.indices) for node in current_nodes], dtype=np.int64)
            logger.info(
                "level %d: max_children=%d nodes=%d mean_size=%.2f "
                "median_size=%.2f min_size=%d max_size=%d mean_children=%.2f",
                level + 1,
                int(max_children),
                len(current_nodes),
                float(sizes.mean()),
                float(np.median(sizes)),
                int(sizes.min()),
                int(sizes.max()),
                effective_branching[-1],
            )

    model.set_tree(assign_centroids, recon_centroids, child_offsets)

    with torch.no_grad():
        z = torch.from_numpy(X)
        out = model(z)
        rec = reconstruction_stats(X, out["z_q"].cpu().numpy())
        codes = out["codes"].cpu().numpy()
    if not np.array_equal(codes, train_codes):
        changed = float((codes != train_codes).any(axis=1).mean())
        logger.info("train reassignment after centroid recompute: %.4f", changed)

    coll = code_collision_stats(codes)
    pref = prefix_stats(codes, D=model.D)
    logger.info(
        "fit done: recon_mse=%.6f mean_cos=%.4f leaf_unique=%d collision_rate=%.4f",
        rec["recon_mse"],
        rec["mean_cos_z_zq"],
        int(coll["n_unique_full_codes"]),
        float(coll["collision_rate"]),
    )
    if pref:
        logger.info("deepest prefix: %s", pref[-1])

    return HSKMeansFitResult(
        train_recon_mse=float(rec["recon_mse"]),
        train_mean_cos=float(rec["mean_cos_z_zq"]),
        branching=list(model.branching),
        nodes_per_level=list(nodes_per_level),
        effective_branching_per_level=effective_branching,
        leaf_vocab_size=int(nodes_per_level[-1]),
        code_vocab_size=int(max(nodes_per_level)),
        min_cluster_size=int(cfg.min_cluster_size),
        n_train=int(n),
        D=int(model.D),
    )
