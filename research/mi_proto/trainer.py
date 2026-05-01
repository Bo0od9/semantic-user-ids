"""Fit MI-PROTO-RQ from raw histories + item audio embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .model import MIProtoConfig, MIProtoQuantizer
from .extract import build_user_interests


@dataclass
class MIProtoFitResult:
    n_train_users: int
    n_train_interests: int
    n_items_used: int
    level_occupancy: list[float]
    level_perplexity: list[float]
    mean_reconstruction_cosine: float
    mean_top_interest_mass: float
    mean_valid_interest_count: float
    cfg: dict[str, Any]


def _code_diagnostics(codes: np.ndarray, z: np.ndarray, z_hat: np.ndarray, K: int) -> dict[str, Any]:
    D = codes.shape[1]
    out: dict[str, Any] = {"level_occupancy": [], "level_perplexity": []}
    for level in range(D):
        counts = np.bincount(codes[:, level], minlength=K).astype(np.float64)
        p = counts[counts > 0] / max(counts.sum(), 1)
        ent = float(-(p * np.log(np.maximum(p, 1e-30))).sum())
        out["level_occupancy"].append(float((counts > 0).sum() / K))
        out["level_perplexity"].append(float(np.exp(ent)))
    cos = np.sum(
        z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12) *
        z_hat / np.maximum(np.linalg.norm(z_hat, axis=1, keepdims=True), 1e-12),
        axis=1,
    )
    out["mean_reconstruction_cosine"] = float(np.mean(cos))
    return out


def fit_mi_proto(
    cfg: MIProtoConfig,
    item_emb: np.ndarray,
    item_used_in_train: np.ndarray,
    train_sequences: dict[int, np.ndarray],
    train_user_ids: np.ndarray,
) -> tuple[MIProtoQuantizer, MIProtoFitResult]:
    """Full fit pipeline."""
    model = MIProtoQuantizer(cfg)
    if item_used_in_train.dtype == bool:
        mask = item_used_in_train
        active_items = item_emb[mask]
    else:
        active_items = item_emb[item_used_in_train]
    model.fit_prototypes(active_items)
    item_protos = model.assign_prototypes(item_emb)

    z_interests, mass, proto_ids, valid = build_user_interests(
        model, train_sequences, train_user_ids, item_protos, item_emb
    )
    flat_valid = valid.reshape(-1)
    z_valid = z_interests[flat_valid]
    codes_valid = model.fit_rq(z_valid)
    z_hat_valid = model.reconstruct_interest_vectors(codes_valid)

    diag = _code_diagnostics(codes_valid, z_valid, z_hat_valid, cfg.K)
    N = int(valid.sum())
    n_users_with_interest = int(valid.any(axis=1).sum())

    result = MIProtoFitResult(
        n_train_users=n_users_with_interest,
        n_train_interests=N,
        n_items_used=int(active_items.shape[0]),
        level_occupancy=diag["level_occupancy"],
        level_perplexity=diag["level_perplexity"],
        mean_reconstruction_cosine=diag["mean_reconstruction_cosine"],
        mean_top_interest_mass=float(mass[:, 0].mean()),
        mean_valid_interest_count=float(valid.sum(axis=1).mean()),
        cfg=cfg.to_dict(),
    )
    setattr(model, "_item_prototypes", item_protos)
    return model, result
