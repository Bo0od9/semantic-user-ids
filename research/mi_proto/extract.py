"""Build per-user interest vectors + encode to MI-PROTO-RQ codes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .model import MIProtoQuantizer, l2_normalize


def _aggregate_user_item(
    user_sequences: dict[int, np.ndarray],
    user_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten {uid -> items_array} into parallel (user_idx, item_id) arrays."""
    rows_u: list[np.ndarray] = []
    rows_i: list[np.ndarray] = []
    uid_to_idx = {int(uid): i for i, uid in enumerate(user_ids)}
    for uid, items in user_sequences.items():
        idx = uid_to_idx.get(int(uid))
        if idx is None or items.size == 0:
            continue
        uniq = np.unique(items)
        rows_u.append(np.full(uniq.shape[0], idx, dtype=np.int32))
        rows_i.append(uniq.astype(np.int32))
    if not rows_u:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(rows_u), np.concatenate(rows_i)


def build_user_interests(
    model: MIProtoQuantizer,
    user_sequences: dict[int, np.ndarray],
    user_ids: np.ndarray,
    item_prototypes: np.ndarray,
    item_emb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (interest_vectors, interest_mass, interest_proto, valid_mask)."""
    G = int(model.cfg.G)
    K_int = int(model.cfg.K_int)
    min_items = int(model.cfg.min_items_per_interest)
    N = len(user_ids)
    u_idx, i_idx = _aggregate_user_item(user_sequences, user_ids)
    proto_of_item = item_prototypes[i_idx]
    hist = np.zeros((N, G), dtype=np.float32)
    np.add.at(hist, (u_idx, proto_of_item), 1.0)
    total = hist.sum(axis=1, keepdims=True)
    mass = hist / np.maximum(total, 1e-12)

    order = np.lexsort(
        (np.broadcast_to(np.arange(G), mass.shape), -mass), axis=1
    )[:, :K_int]
    top_mass = np.take_along_axis(mass, order, axis=1)
    valid_mask = top_mass > 0

    d = item_emb.shape[1]
    z_flat = np.zeros((N * K_int, d), dtype=np.float32)
    n_items_per_interest = np.zeros((N, K_int), dtype=np.int32)

    from collections import defaultdict

    by_user_proto: dict[tuple[int, int], list[int]] = defaultdict(list)
    for u, i, p in zip(u_idx, i_idx, proto_of_item, strict=True):
        by_user_proto[(int(u), int(p))].append(int(i))
    for user_row in range(N):
        for rank in range(K_int):
            if not valid_mask[user_row, rank]:
                continue
            p = int(order[user_row, rank])
            items = by_user_proto.get((user_row, p), [])
            if len(items) < min_items:
                pass
            if not items:
                valid_mask[user_row, rank] = False
                continue
            v = item_emb[np.asarray(items, dtype=np.int32)].sum(axis=0)
            nrm = np.linalg.norm(v)
            if nrm <= 1e-12:
                valid_mask[user_row, rank] = False
                continue
            z_flat[user_row * K_int + rank] = v / nrm
            n_items_per_interest[user_row, rank] = len(items)

    return z_flat, top_mass.astype(np.float32), order.astype(np.int32), valid_mask


def encode_users(
    model: MIProtoQuantizer,
    interest_vectors: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Encode per-interest vectors to (N, K_int, D) RQ codes. Invalid slots = -1."""
    N, K_int = valid_mask.shape
    D = int(model.cfg.D)
    codes = np.full((N, K_int, D), -1, dtype=np.int32)
    flat = interest_vectors.reshape(N * K_int, -1)
    flat_valid = valid_mask.reshape(-1)
    if flat_valid.any():
        c_valid = model.encode_interest_vectors(flat[flat_valid])
        flat_codes = np.full((N * K_int, D), -1, dtype=np.int32)
        flat_codes[flat_valid] = c_valid
        codes = flat_codes.reshape(N, K_int, D)
    return codes


def primary_codes(codes: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Return (N, D) primary-interest codes — rank 1 by mass; -1 if all invalid."""
    N, K_int, D = codes.shape
    primary = codes[:, 0, :].copy()
    invalid_rows = (codes[:, 0, 0] < 0)
    primary[invalid_rows] = -1
    return primary


def save_multi_interest_parquet(
    user_ids: np.ndarray,
    codes: np.ndarray,
    mass: np.ndarray,
    proto_ids: np.ndarray,
    valid_mask: np.ndarray,
    split: str,
    run_name: str,
    out_dir: Path,
) -> Path:
    N, K_int, D = codes.shape
    rows = []
    for n in range(N):
        for k in range(K_int):
            rows.append({
                "user_id": int(user_ids[n]),
                "split": split,
                "run_name": run_name,
                "interest_rank": k + 1,
                "prototype_id": int(proto_ids[n, k]),
                "mass": float(mass[n, k]),
                "level_1": int(codes[n, k, 0]) if D > 0 else -1,
                "level_2": int(codes[n, k, 1]) if D > 1 else -1,
                "level_3": int(codes[n, k, 2]) if D > 2 else -1,
                "level_4": int(codes[n, k, 3]) if D > 3 else -1,
                "sid_tuple": (
                    "MI_" + "_".join(f"{int(codes[n, k, m]):02d}" for m in range(D))
                    if bool(valid_mask[n, k]) else "MI_PAD"
                ),
                "valid": bool(valid_mask[n, k]),
            })
    df = pd.DataFrame(rows)
    path = out_dir / f"multi_interest_{split}.parquet"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path
