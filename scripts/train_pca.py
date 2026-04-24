"""Fit PCA on ``z_u^content`` and save projections for every split."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from src.data import PCA_DIR, USER_VECTORS_DIR  # noqa: E402
from src.pca import fit_pca, project, save_pca  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_split(source_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    vecs_path = source_dir / f"{split}_vecs.npy"
    uids_path = source_dir / f"{split}_user_ids.npy"
    if not vecs_path.exists() or not uids_path.exists():
        raise FileNotFoundError(
            f"{split} arrays not found under {source_dir}. "
            "Did SASRec-Content training finish and write user_vectors?"
        )
    vecs = np.load(vecs_path)
    uids = np.load(uids_path)
    if vecs.shape[0] != uids.shape[0]:
        raise RuntimeError(
            f"{split}: vecs ({vecs.shape[0]}) and uids ({uids.shape[0]}) misaligned"
        )
    return vecs, uids


def _reconstruction_errors_per_k(
    vectors: np.ndarray,
    projections: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
    ks: list[int],
) -> dict[str, dict[str, float]]:
    """Compute both reconstruction error forms for a list of k."""
    X = vectors.astype(np.float64)
    d = X.shape[1]
    out: dict[str, dict[str, float]] = {}
    for k in ks:
        if k < 1 or k > projections.shape[1]:
            continue
        V = components[:k].astype(np.float64)
        Zk = projections[:, :k].astype(np.float64)
        recon = Zk @ V + mean.astype(np.float64)
        diff_sq = (X - recon) ** 2
        sse_per_user = float(diff_sq.sum(axis=1).mean())
        mse_per_element = float(diff_sq.mean())
        out[str(k)] = {
            "sse_per_user": sse_per_user,
            "mse_per_element": mse_per_element,
        }
        assert abs(sse_per_user / d - mse_per_element) < 1e-9, (
            "sse_per_user / d must equal mse_per_element within fp tolerance"
        )
    return out


@hydra.main(version_base=None, config_path="../configs", config_name="pca")
def main(cfg: DictConfig) -> None:
    set_seed(int(cfg.seed), cudnn_deterministic=True)

    source_dir = USER_VECTORS_DIR / cfg.source_run
    out_dir = PCA_DIR / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("source: %s", source_dir)
    logger.info("output: %s", out_dir)

    train_vecs, train_uids = _load_split(source_dir, "train")
    val_vecs, val_uids = _load_split(source_dir, "val")
    test_vecs, test_uids = _load_split(source_dir, "test")
    logger.info(
        "loaded vectors: train=%s val=%s test=%s",
        train_vecs.shape, val_vecs.shape, test_vecs.shape,
    )

    result = fit_pca(train_vecs, center=bool(cfg.center))
    logger.info(
        "PCA fit: n_components=%d, cum_var@5=%.4f, cum_var@10=%.4f, cum_var@32=%.4f",
        result.n_components,
        float(result.cumulative_variance()[min(4, result.n_components - 1)]),
        float(result.cumulative_variance()[min(9, result.n_components - 1)]),
        float(result.cumulative_variance()[min(31, result.n_components - 1)]),
    )
    logger.info(
        "k to explain variance: 50%%→%d, 80%%→%d, 90%%→%d, 95%%→%d",
        result.components_for_variance(0.5),
        result.components_for_variance(0.8),
        result.components_for_variance(0.9),
        result.components_for_variance(0.95),
    )

    save_pca(result, out_dir)

    proj_train = project(result, train_vecs)
    proj_val = project(result, val_vecs)
    proj_test = project(result, test_vecs)
    np.save(out_dir / "projections_train.npy", proj_train)
    np.save(out_dir / "projections_val.npy", proj_val)
    np.save(out_dir / "projections_test.npy", proj_test)
    np.save(out_dir / "user_ids_train.npy", train_uids)
    np.save(out_dir / "user_ids_val.npy", val_uids)
    np.save(out_dir / "user_ids_test.npy", test_uids)

    ks_probe = sorted(
        {1, 2, 4, 5, 8, 10, 12, 15, 16, 20, 24, 32, 48, result.n_components}
        & set(range(1, result.n_components + 1))
    )
    err_train = _reconstruction_errors_per_k(
        train_vecs, proj_train, result.mean, result.components, ks_probe
    )
    err_val = _reconstruction_errors_per_k(
        val_vecs, proj_val, result.mean, result.components, ks_probe
    )
    err_test = _reconstruction_errors_per_k(
        test_vecs, proj_test, result.mean, result.components, ks_probe
    )
    with open(out_dir / "reconstruction_errors.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema": {
                    "sse_per_user": "mean over users of ‖z − recon‖² (matches plan §1.3)",
                    "mse_per_element": "mean over (user, dim) entries (matches PyTorch F.mse_loss)",
                    "relation": "mse_per_element = sse_per_user / d_model",
                },
                "d_model": result.d_model,
                "train": err_train,
                "val": err_val,
                "test": err_test,
            },
            f, indent=2, ensure_ascii=False,
        )

    def _sse(k_key: str) -> float:
        entry = err_train.get(k_key)
        return entry["sse_per_user"] if entry else float("nan")

    logger.info(
        "reconstruction SSE per user (train): k=5→%.4f k=10→%.4f k=32→%.4f k=%d→%.4e",
        _sse("5"), _sse("10"), _sse("32"),
        result.n_components,
        _sse(str(result.n_components)),
    )

    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))

    logger.info("DONE. artifacts in %s", out_dir)


if __name__ == "__main__":
    main()
