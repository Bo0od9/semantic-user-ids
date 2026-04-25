"""Build per-user residual vectors ``z_content - A @ z_id``."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.data.paths import USER_VECTORS_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


ID_RUN = "sasrec_id_seed42"
CONTENT_RUN = "sasrec_content_seed42_mean"
RESIDUAL_RUN = "sasrec_content_residual_seed42"


def _load_split(run: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    base = USER_VECTORS_DIR / run
    v = np.load(base / f"{split}_vecs.npy").astype(np.float64, copy=False)
    u = np.load(base / f"{split}_user_ids.npy").astype(np.int64, copy=False)
    assert v.shape[0] == u.shape[0]
    return v, u


def _intersect_by_uid(
    v_a: np.ndarray, u_a: np.ndarray,
    v_b: np.ndarray, u_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(uids_common_sorted, v_a_aligned, v_b_aligned)``."""
    set_a = set(int(x) for x in u_a)
    set_b = set(int(x) for x in u_b)
    common = sorted(set_a & set_b)
    pos_a = {int(x): i for i, x in enumerate(u_a)}
    pos_b = {int(x): i for i, x in enumerate(u_b)}
    idx_a = np.asarray([pos_a[u] for u in common], dtype=np.int64)
    idx_b = np.asarray([pos_b[u] for u in common], dtype=np.int64)
    return np.asarray(common, dtype=np.int64), v_a[idx_a], v_b[idx_b]


def main() -> None:
    out_dir = USER_VECTORS_DIR / RESIDUAL_RUN
    out_dir.mkdir(parents=True, exist_ok=True)

    id_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ct_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        id_vecs[split] = _load_split(ID_RUN, split)
        ct_vecs[split] = _load_split(CONTENT_RUN, split)

    common_train, Z_id_train, Z_ct_train = _intersect_by_uid(*id_vecs["train"], *ct_vecs["train"])
    common_val, Z_id_val, Z_ct_val = _intersect_by_uid(*id_vecs["val"], *ct_vecs["val"])
    common_test, Z_id_test, Z_ct_test = _intersect_by_uid(*id_vecs["test"], *ct_vecs["test"])
    logger.info(
        f"intersection sizes: train={len(common_train)}, val={len(common_val)}, "
        f"test={len(common_test)}"
    )

    id_mean = Z_id_train.mean(axis=0, keepdims=True)
    ct_mean = Z_ct_train.mean(axis=0, keepdims=True)
    Z_id_c = Z_id_train - id_mean
    Z_ct_c = Z_ct_train - ct_mean

    A, _, rank_id, sv = np.linalg.lstsq(Z_id_c, Z_ct_c, rcond=None)
    logger.info(
        f"regression: A.shape={A.shape} rank(Z_id)={int(rank_id)} "
        f"top5 singular values={sv[:5].tolist()}"
    )

    def _make_residual(Z_id: np.ndarray, Z_ct: np.ndarray) -> tuple[np.ndarray, float]:
        pred = (Z_id - id_mean) @ A + ct_mean
        resid = Z_ct - pred
        ss_res = float(((Z_ct - pred) ** 2).sum())
        ss_tot = float(((Z_ct - Z_ct.mean(axis=0, keepdims=True)) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return resid, r2

    resid_train, r2_train = _make_residual(Z_id_train, Z_ct_train)
    resid_val, r2_val = _make_residual(Z_id_val, Z_ct_val)
    resid_test, r2_test = _make_residual(Z_id_test, Z_ct_test)

    ortho_residual = float(np.abs(Z_id_c.T @ resid_train).max())
    logger.info(f"sanity: max|Z_id_c^T @ resid_train| = {ortho_residual:.3e} (should be ≈ 0)")
    assert ortho_residual < 1e-6, f"residual not orthogonal to Z_id on train: {ortho_residual}"

    def _stats(name: str, Z_ct: np.ndarray, resid: np.ndarray, r2: float) -> dict:
        ct_norm_mean = float(np.linalg.norm(Z_ct, axis=1).mean())
        resid_norm_mean = float(np.linalg.norm(resid, axis=1).mean())
        return {
            "split": name,
            "n_users": int(Z_ct.shape[0]),
            "z_content_norm_mean": ct_norm_mean,
            "residual_norm_mean": resid_norm_mean,
            "residual_over_content_ratio": resid_norm_mean / max(ct_norm_mean, 1e-12),
            "r2_linear": r2,
        }

    stats = [
        _stats("train", Z_ct_train, resid_train, r2_train),
        _stats("val", Z_ct_val, resid_val, r2_val),
        _stats("test", Z_ct_test, resid_test, r2_test),
    ]
    for s in stats:
        logger.info(
            f"{s['split']}: n={s['n_users']}, "
            f"||z_content||={s['z_content_norm_mean']:.3f}, "
            f"||residual||={s['residual_norm_mean']:.3f} "
            f"({100 * s['residual_over_content_ratio']:.1f}% of content), "
            f"R²_lin={s['r2_linear']:.3f}"
        )

    np.save(out_dir / "train_vecs.npy", resid_train.astype(np.float32))
    np.save(out_dir / "train_user_ids.npy", common_train.astype(np.int64))
    np.save(out_dir / "val_vecs.npy", resid_val.astype(np.float32))
    np.save(out_dir / "val_user_ids.npy", common_val.astype(np.int64))
    np.save(out_dir / "test_vecs.npy", resid_test.astype(np.float32))
    np.save(out_dir / "test_user_ids.npy", common_test.astype(np.int64))

    (out_dir / "projection.json").write_text(
        json.dumps(
            {
                "id_source_run": ID_RUN,
                "content_source_run": CONTENT_RUN,
                "residual_run": RESIDUAL_RUN,
                "rank_Z_id_train": int(rank_id),
                "top5_singular_values": [float(x) for x in sv[:5]],
                "max_abs_Z_id_T_residual_on_train": ortho_residual,
                "stats_per_split": stats,
                "A_fro_norm": float(np.linalg.norm(A, ord="fro")),
                "id_mean_fro_norm": float(np.linalg.norm(id_mean)),
                "content_mean_fro_norm": float(np.linalg.norm(ct_mean)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info(f"DONE. wrote {out_dir}")


if __name__ == "__main__":
    main()
