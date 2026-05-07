"""Replace ``z_u^content`` with alternative representations at the application stage."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    RESULTS_DIR,
    SAVED_DIR,
    build_targets,
    load_item_id_map,
)
from src.metrics import (  # noqa: E402
    Embeddings,
    calc_metrics,
    per_user_primary,
    rank_items,
)
from src.utils.io import save_metrics  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

METRIC_NAMES = [
    f"{m}@{k}"
    for m in ("recall", "ndcg", "hitrate", "coverage")
    for k in (10, 100)
]


def _load_codebooks(rqvae_run: str) -> list[np.ndarray]:
    state = torch.load(
        SAVED_DIR / rqvae_run / "model_best.pth",
        map_location="cpu",
        weights_only=True,
    )
    sd = state["model_state_dict"]
    level_keys = sorted(
        k for k in sd if k.startswith("codebooks.") and k.endswith(".codebook")
    )
    return [sd[k].numpy().astype(np.float32) for k in level_keys]


def _build_z_q(codes: np.ndarray, codebooks: list[np.ndarray]) -> np.ndarray:
    D = codes.shape[1]
    assert D == len(codebooks), f"codes have {D} levels but {len(codebooks)} codebooks"
    d_model = codebooks[0].shape[-1]
    out = np.zeros((codes.shape[0], d_model), dtype=np.float32)
    for d in range(D):
        out += codebooks[d][codes[:, d]]
    return out


def _row_shuffle(vecs: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(vecs.shape[0])
    return vecs[perm].copy()


def _pca_k_for_matched_mse(pca_dir: Path, target_mse: float) -> int:
    """Pick smallest ``k`` whose PCA reconstruction test MSE is ≥ ``target_mse``"""
    with open(pca_dir / "reconstruction_errors.json", encoding="utf-8") as f:
        err = json.load(f)
    test_errors = err["test"]
    ks = sorted(int(k) for k in test_errors)
    chosen = ks[-1]
    best_delta = float("inf")
    for k in ks:
        entry = test_errors[str(k)]
        mse = float(entry.get("mse_per_element", entry.get("mse")))
        delta = abs(mse - target_mse)
        if delta < best_delta:
            best_delta = delta
            chosen = k
    return chosen


def _pca_reconstruct(vecs: np.ndarray, pca_dir: Path, k: int) -> np.ndarray:
    mean = np.load(pca_dir / "mean.npy").astype(np.float32)
    components = np.load(pca_dir / "components.npy").astype(np.float32)
    W_k = components[:k]
    centered = vecs - mean
    projected = centered @ W_k.T
    recon = projected @ W_k + mean
    return recon.astype(np.float32)


def _evaluate(
    uids: np.ndarray,
    vecs: np.ndarray,
    item_matrix: np.ndarray,
    targets,
    metric_names: list[str],
    primary_k: int,
):
    z_t = torch.from_numpy(vecs.astype(np.float32))
    users_emb = Embeddings(ids=torch.from_numpy(uids.astype(np.int64)), embeddings=z_t)
    item_matrix_t = torch.from_numpy(item_matrix.astype(np.float32))
    item_ids = torch.arange(item_matrix.shape[0], dtype=torch.long)
    items_emb = Embeddings(ids=item_ids, embeddings=item_matrix_t)
    max_k = max(int(m.split("@")[1]) for m in metric_names)
    ranked = rank_items(users_emb, items_emb, num_items=max_k, show_progress=False)
    metrics = calc_metrics(ranked, targets, metric_names)
    pu = per_user_primary(ranked, targets, k=primary_k)
    return metrics, pu


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split-set", type=str, default="full")
    parser.add_argument("--rqvae-template", default="rqvae_D4_K256_seed{seed}")
    parser.add_argument("--sasrec-content-template", default="sasrec_content_seed{seed}_mean")
    parser.add_argument("--pca-template", default="pca_on_sasrec_content_seed{seed}_mean")
    parser.add_argument("--permute-seed-offset", type=int, default=0)
    args = parser.parse_args()

    item_map = load_item_id_map()

    all_rows: list[dict] = []

    for seed in args.seeds:
        logger.info(f"=== seed {seed} ===")
        rqvae_run = args.rqvae_template.format(seed=seed)
        content_run = args.sasrec_content_template.format(seed=seed)
        pca_run = args.pca_template.format(seed=seed)

        content_dir = ARTIFACTS_DIR / "user_vectors" / content_run
        codes_dir = ARTIFACTS_DIR / "user_codes" / rqvae_run
        pca_dir = ARTIFACTS_DIR / "pca" / pca_run

        item_matrix = np.load(content_dir / "item_matrix.npy")
        codebooks = _load_codebooks(rqvae_run)

        rqvae_test_vecs = np.load(content_dir / "test_vecs.npy").astype(np.float32)
        rqvae_test_codes = np.load(codes_dir / "test_codes.npy").astype(np.int64)
        rqvae_test_zq = _build_z_q(rqvae_test_codes, codebooks)
        rqvae_mse_test = float(np.mean((rqvae_test_vecs - rqvae_test_zq) ** 2))
        logger.info(f"RQ-VAE test MSE = {rqvae_mse_test:.6f}")
        pca_k = _pca_k_for_matched_mse(pca_dir, target_mse=rqvae_mse_test)
        logger.info(f"Matched PCA k = {pca_k}")

        variants = ["baseline", "z_q_rqvae", "z_q_permuted", "z_u_pca_recon"]
        for split in ("val", "test"):
            targets = build_targets(args.split_set, split, item_map, device="cpu")
            base_vecs = np.load(content_dir / f"{split}_vecs.npy").astype(np.float32)
            uids = np.load(content_dir / f"{split}_user_ids.npy").astype(np.int64)
            codes = np.load(codes_dir / f"{split}_codes.npy").astype(np.int64)
            code_uids = np.load(codes_dir / f"{split}_user_ids.npy").astype(np.int64)
            assert np.array_equal(uids, code_uids), (
                f"uid mismatch between content and codes for {split}"
            )

            z_q = _build_z_q(codes, codebooks)
            z_q_permuted = _row_shuffle(z_q, seed + args.permute_seed_offset + {"val": 1000, "test": 2000}[split])
            z_u_pca = _pca_reconstruct(base_vecs, pca_dir, pca_k)

            for variant_name, vecs in zip(
                variants, [base_vecs, z_q, z_q_permuted, z_u_pca], strict=True
            ):
                metrics, _pu = _evaluate(
                    uids=uids,
                    vecs=vecs,
                    item_matrix=item_matrix,
                    targets=targets,
                    metric_names=METRIC_NAMES,
                    primary_k=10,
                )
                flat = {
                    f"{m}@{k}": float(v)
                    for m, per_k in metrics.items()
                    for k, v in per_k.items()
                }
                row = {
                    "seed": seed,
                    "variant": variant_name,
                    "split": split,
                    "pca_k_matched": pca_k if variant_name == "z_u_pca_recon" else None,
                    "rqvae_mse_test": rqvae_mse_test if variant_name != "baseline" else None,
                    **flat,
                }
                all_rows.append(row)
                logger.info(
                    f"  {variant_name:18s} {split:5s}  "
                    f"R@10={flat['recall@10']:.4f} N@10={flat['ndcg@10']:.4f} "
                    f"H@10={flat['hitrate@10']:.4f} C@10={flat['coverage@10']:.4f}"
                )

    out_path = RESULTS_DIR / "exp_3_8.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(all_rows).write_csv(out_path)
    logger.info(f"wrote {out_path}")


if __name__ == "__main__":
    main()
