"""Quality diagnostics for RQ-VAE codes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, TypedDict

import numpy as np
import torch


__all__ = [
    "reconstruction_stats",
    "neighbor_overlap",
    "prefix_stats",
    "code_collision_stats",
    "level_contribution_stats",
    "seed_stability",
    "PrefixStat",
]


class PrefixStat(TypedDict):
    k: int
    n_groups: int
    mean_group_size: float
    median_group_size: float
    min_group_size: int
    max_group_size: int
    pct_singletons: float
    pct_groups_ge_5: float




def _to_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def reconstruction_stats(
    z: np.ndarray | torch.Tensor,
    z_q: np.ndarray | torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Per-vector closeness metrics between ``z`` and ``z_q``."""
    z_np = _to_numpy(z).astype(np.float64)
    zq_np = _to_numpy(z_q).astype(np.float64)
    assert z_np.shape == zq_np.shape, f"shape mismatch: {z_np.shape} vs {zq_np.shape}"
    n, d = z_np.shape

    z_norm = np.linalg.norm(z_np, axis=1)
    zq_norm = np.linalg.norm(zq_np, axis=1)
    denom = np.maximum(z_norm * zq_norm, eps)
    cos = (z_np * zq_np).sum(axis=1) / denom

    diff = z_np - zq_np
    l2 = np.linalg.norm(diff, axis=1)

    mse = float((diff ** 2).mean())

    return {
        "mean_cos_z_zq": float(cos.mean()),
        "median_cos_z_zq": float(np.median(cos)),
        "mean_l2_z_zq": float(l2.mean()),
        "recon_mse": mse,
        "n_users": int(n),
        "d": int(d),
    }




def _cosine_topk(x: np.ndarray, k: int) -> np.ndarray:
    """Return top-k cosine neighbour indices per row, excluding the row itself."""
    n = x.shape[0]
    assert k + 1 <= n, f"k+1={k + 1} > n={n}"
    x = x.astype(np.float32, copy=False)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    xn = x / norm
    sims = xn @ xn.T
    np.fill_diagonal(sims, -np.inf)
    idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    return idx.astype(np.int64)


def neighbor_overlap(
    z: np.ndarray | torch.Tensor,
    z_q: np.ndarray | torch.Tensor,
    k: int,
) -> float:
    """Mean fraction of overlap between top-k cosine neighbours of ``z`` and ``z_q``."""
    z_np = _to_numpy(z)
    zq_np = _to_numpy(z_q)
    assert z_np.shape == zq_np.shape, f"shape mismatch: {z_np.shape} vs {zq_np.shape}"
    n = z_np.shape[0]
    if n <= k:
        return 0.0
    nn_z = _cosine_topk(z_np, k)
    nn_zq = _cosine_topk(zq_np, k)
    overlaps = np.empty(n, dtype=np.float64)
    for i in range(n):
        a = set(nn_z[i].tolist())
        b = set(nn_zq[i].tolist())
        overlaps[i] = len(a & b) / k
    return float(overlaps.mean())




def _group_sizes(keys: np.ndarray) -> np.ndarray:
    """Sizes of equivalence-key groups; keys themselves are not returned."""
    if keys.ndim == 1:
        _, counts = np.unique(keys, return_counts=True)
        return counts
    order = np.lexsort(keys.T[::-1])
    sorted_keys = keys[order]
    diffs = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
    group_starts = np.concatenate(([0], np.where(diffs)[0] + 1, [len(sorted_keys)]))
    return np.diff(group_starts)


def prefix_stats(codes: np.ndarray, D: int | None = None) -> list[PrefixStat]:
    """Per-prefix-length 1..D group-size statistics."""
    codes_np = _to_numpy(codes).astype(np.int64)
    assert codes_np.ndim == 2, f"expected (N, D), got {codes_np.shape}"
    n, d_full = codes_np.shape
    D_eff = int(D) if D is not None else d_full
    assert 1 <= D_eff <= d_full, f"D={D_eff} not in [1, {d_full}]"

    results: list[PrefixStat] = []
    for k in range(1, D_eff + 1):
        prefix = codes_np[:, :k]
        sizes = _group_sizes(prefix)
        n_groups = int(sizes.shape[0])
        pct_singletons = float((sizes == 1).sum()) / n_groups if n_groups else 0.0
        pct_ge_5 = float((sizes >= 5).sum()) / n_groups if n_groups else 0.0
        results.append(
            PrefixStat(
                k=k,
                n_groups=n_groups,
                mean_group_size=float(sizes.mean()) if n_groups else 0.0,
                median_group_size=float(np.median(sizes)) if n_groups else 0.0,
                min_group_size=int(sizes.min()) if n_groups else 0,
                max_group_size=int(sizes.max()) if n_groups else 0,
                pct_singletons=pct_singletons,
                pct_groups_ge_5=pct_ge_5,
            )
        )
    return results


def code_collision_stats(codes: np.ndarray) -> dict[str, float]:
    """Uniqueness of the full code and collision rate."""
    codes_np = _to_numpy(codes).astype(np.int64)
    assert codes_np.ndim == 2, f"expected (N, D), got {codes_np.shape}"
    n = codes_np.shape[0]
    sizes = _group_sizes(codes_np)
    n_unique = int(sizes.shape[0])
    n_users_in_nonsingleton = int(((sizes > 1) * sizes).sum())
    return {
        "n_users": n,
        "n_unique_full_codes": n_unique,
        "unique_ratio": float(n_unique) / max(n, 1),
        "collision_rate": float(n_users_in_nonsingleton) / max(n, 1),
    }




def level_contribution_stats(
    quantized_per_level: Sequence[np.ndarray | torch.Tensor],
    residuals_per_level: Sequence[np.ndarray | torch.Tensor],
    z: np.ndarray | torch.Tensor,
) -> dict[str, Any]:
    """Per-level contribution and residual energy after each level."""
    q_list = [_to_numpy(q).astype(np.float64) for q in quantized_per_level]
    r_list = [_to_numpy(r).astype(np.float64) for r in residuals_per_level]
    z_np = _to_numpy(z).astype(np.float64)

    D = len(q_list)
    assert len(r_list) == D + 1, (
        f"residuals_per_level len {len(r_list)} must equal D+1={D + 1}"
    )
    assert r_list[0].shape == z_np.shape, (
        f"residuals[0] must be z; got {r_list[0].shape} vs z {z_np.shape}"
    )

    per_level_norm: list[float] = []
    per_level_sqnorm: list[float] = []
    for q in q_list:
        sq = (q ** 2).sum(axis=-1)
        per_level_sqnorm.append(float(sq.mean()))
        per_level_norm.append(float(np.sqrt(sq).mean()))

    residual_energy: list[float] = [float((r ** 2).sum(axis=-1).mean()) for r in r_list]
    base = residual_energy[0]
    relative_drop: list[float] = []
    for i in range(D):
        drop = (residual_energy[i] - residual_energy[i + 1]) / max(base, 1e-12)
        relative_drop.append(float(drop))

    return {
        "per_level_mean_norm": per_level_norm,
        "per_level_mean_sqnorm": per_level_sqnorm,
        "residual_energy_after_level": residual_energy,
        "relative_drop_per_level": relative_drop,
        "energy_captured_ratio": float(1.0 - residual_energy[-1] / max(base, 1e-12)),
    }




def seed_stability(
    codes_by_seed: dict[int, np.ndarray],
    zq_by_seed: dict[int, np.ndarray] | None = None,
    user_ids_by_seed: dict[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Code agreement and ``z_q`` cosine across seeds for the same users."""
    seeds = sorted(codes_by_seed.keys())
    assert len(seeds) >= 2, f"need at least 2 seeds, got {seeds}"
    code_arrs = [codes_by_seed[s] for s in seeds]

    if user_ids_by_seed is not None:
        uid_arrs = [user_ids_by_seed[s] for s in seeds]
        common = uid_arrs[0]
        for u in uid_arrs[1:]:
            common = np.intersect1d(common, u)
        aligned: list[np.ndarray] = []
        for c, u in zip(code_arrs, uid_arrs, strict=True):
            pos = np.searchsorted(np.sort(u), common)
            order = np.argsort(u)
            idx_in_u = order[pos]
            aligned.append(c[idx_in_u])
        code_arrs = aligned
        n_common = int(len(common))
    else:
        sizes = [c.shape[0] for c in code_arrs]
        assert len(set(sizes)) == 1, (
            f"sizes differ across seeds {dict(zip(seeds, sizes, strict=True))}; "
            "pass user_ids_by_seed to align"
        )
        n_common = sizes[0]

    D = code_arrs[0].shape[1]
    stacked = np.stack(code_arrs, axis=0)
    level_match = (stacked == stacked[0:1]).all(axis=0)
    per_level_match_rate = [float(level_match[:, d].mean()) for d in range(D)]
    full_match_rate = float(level_match.all(axis=1).mean())

    out: dict[str, Any] = {
        "seeds": seeds,
        "n_users_common": n_common,
        "D": int(D),
        "full_code_match_rate": full_match_rate,
        "per_level_match_rate": per_level_match_rate,
    }

    if zq_by_seed is not None:
        zq_arrs = [zq_by_seed[s] for s in seeds]
        if user_ids_by_seed is not None:
            aligned_zq: list[np.ndarray] = []
            uid_arrs = [user_ids_by_seed[s] for s in seeds]
            common = uid_arrs[0]
            for u in uid_arrs[1:]:
                common = np.intersect1d(common, u)
            for zq, u in zip(zq_arrs, uid_arrs, strict=True):
                order = np.argsort(u)
                pos = np.searchsorted(np.sort(u), common)
                aligned_zq.append(zq[order[pos]])
            zq_arrs = aligned_zq
        pair_cos: list[dict[str, Any]] = []
        all_cos: list[float] = []
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                a = zq_arrs[i].astype(np.float64)
                b = zq_arrs[j].astype(np.float64)
                na = np.linalg.norm(a, axis=1)
                nb = np.linalg.norm(b, axis=1)
                denom = np.maximum(na * nb, 1e-12)
                cos = (a * b).sum(axis=1) / denom
                m = float(cos.mean())
                pair_cos.append({
                    "seed_a": seeds[i],
                    "seed_b": seeds[j],
                    "mean_cos_zq": m,
                })
                all_cos.append(m)
        out["mean_cos_zq_by_pair"] = pair_cos
        out["mean_cos_zq"] = float(np.mean(all_cos)) if all_cos else 0.0

    return out




@torch.no_grad()
def run_model_on_vectors(
    model: torch.nn.Module,
    vectors: np.ndarray,
    batch_size: int,
    device: torch.device | str,
) -> dict[str, np.ndarray]:
    """Run the RQ-VAE on ``vectors`` and collect everything needed for analysis."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    was_training = model.training
    model.eval()
    try:
        n = vectors.shape[0]
        chunks_z: list[np.ndarray] = []
        chunks_zq: list[np.ndarray] = []
        chunks_codes: list[np.ndarray] = []
        chunks_q: list[list[np.ndarray]] = []
        chunks_r: list[list[np.ndarray]] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            z = torch.from_numpy(vectors[start:end]).to(dev)
            out = model(z)
            chunks_z.append(z.cpu().numpy())
            chunks_zq.append(out["z_q"].cpu().numpy())
            chunks_codes.append(out["codes"].cpu().numpy().astype(np.int64))
            chunks_q.append([q.cpu().numpy() for q in out["quantized_per_level"]])
            chunks_r.append([r.cpu().numpy() for r in out["residuals_per_level"]])
        z_all = np.concatenate(chunks_z, axis=0)
        zq_all = np.concatenate(chunks_zq, axis=0)
        codes_all = np.concatenate(chunks_codes, axis=0)
        D = len(chunks_q[0])
        D_plus_1 = len(chunks_r[0])
        q_per_level = [np.concatenate([c[d] for c in chunks_q], axis=0) for d in range(D)]
        r_per_level = [np.concatenate([c[d] for c in chunks_r], axis=0) for d in range(D_plus_1)]
        return {
            "z": z_all,
            "z_q": zq_all,
            "codes": codes_all,
            "quantized_per_level": q_per_level,
            "residuals_per_level": r_per_level,
        }
    finally:
        model.train(was_training)


def flatten_prefix_stats_for_csv(
    prefix: Iterable[PrefixStat],
    split: str,
) -> list[dict[str, Any]]:
    """Flatten a list of ``PrefixStat`` to plain rows for a CSV aggregate."""
    rows: list[dict[str, Any]] = []
    for row in prefix:
        flat = dict(row)
        flat["split"] = split
        rows.append(flat)
    return rows
