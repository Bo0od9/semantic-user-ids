"""Run the representation-substitution test across all semantic-ID approaches."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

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




def _rq_sum(sd: dict, prefix: str, codes: np.ndarray) -> np.ndarray:
    """Generic ``Σ_d codebook_d[codes[:, d]]`` for RQ-style state dicts."""
    level_keys = sorted(
        k for k in sd
        if k.startswith(prefix) and k.endswith(".codebook")
    )
    D = codes.shape[1]
    assert len(level_keys) == D, (
        f"codes have D={D} levels but state_dict has {len(level_keys)} codebooks"
    )
    codebooks = [sd[k].numpy().astype(np.float32) for k in level_keys]
    d_model = codebooks[0].shape[-1]
    out = np.zeros((codes.shape[0], d_model), dtype=np.float32)
    for d in range(D):
        out += codebooks[d][codes[:, d]]
    return out


def _reconstruct_rqvae(sd: dict, codes: np.ndarray, **_: object) -> np.ndarray:
    return _rq_sum(sd, prefix="codebooks.", codes=codes)


def _reconstruct_rkmeans(sd: dict, codes: np.ndarray, **_: object) -> np.ndarray:
    return _rq_sum(sd, prefix="codebooks.", codes=codes)


def _reconstruct_rkmeans_decorr(sd: dict, codes: np.ndarray, **_: object) -> np.ndarray:
    """Per-level inverse whitening: ``Σ_d (cb_d[c_d] · A_inv[d].T + means[d])``."""
    D = codes.shape[1]
    codebooks = [
        sd[f"codebooks.{d}.codebook"].numpy().astype(np.float32) for d in range(D)
    ]
    A_inv = sd["A_inv"].numpy().astype(np.float32)
    means = sd["means"].numpy().astype(np.float32)
    d_model = codebooks[0].shape[-1]
    out = np.zeros((codes.shape[0], d_model), dtype=np.float32)
    for d in range(D):
        q_assignment = codebooks[d][codes[:, d]]
        q_input = q_assignment @ A_inv[d].T + means[d]
        out += q_input
    return out


def _reconstruct_hskmeans(sd: dict, codes: np.ndarray, **_: object) -> np.ndarray:
    """HSK-Means: leaf centroid for each user (last level)."""
    last_level = codes.shape[1] - 1
    leaf_centroids = sd[f"recon_centroids_{last_level}"].numpy().astype(np.float32)
    return leaf_centroids[codes[:, last_level]]


def _reconstruct_whitened(sd: dict, codes: np.ndarray, **_: object) -> np.ndarray:
    """Whitened RQ-VAE: ``A_inv · (Σ_d cb_d[c_d]) + μ``."""
    y_q = _rq_sum(sd, prefix="inner.codebooks.", codes=codes)
    A_inv = sd["A_inv_buf"].numpy().astype(np.float32)
    mean = sd["mean_buf"].numpy().astype(np.float32)
    return y_q @ A_inv.T + mean


def _reconstruct_tiger_default(sd: dict, codes: np.ndarray, **_: object) -> np.ndarray:
    """TIGER default: ``decoder(Σ_d embedding_d[codes[:, d]])``."""
    D = codes.shape[1]
    emb_layers = [
        sd[f"layers.{d}.embedding.weight"].numpy().astype(np.float32) for d in range(D)
    ]
    embed_dim = emb_layers[0].shape[-1]
    z_q_latent = np.zeros((codes.shape[0], embed_dim), dtype=np.float32)
    for d in range(D):
        z_q_latent += emb_layers[d][codes[:, d]]
    w0 = sd["decoder.mlp.0.weight"].numpy().astype(np.float32)
    w2 = sd["decoder.mlp.2.weight"].numpy().astype(np.float32)
    h = z_q_latent @ w0.T
    np.maximum(h, 0.0, out=h)
    z_q = h @ w2.T
    return z_q.astype(np.float32)


def _reconstruct_tiger_tuned(sd: dict, codes: np.ndarray, **_: object) -> np.ndarray:
    """TIGER tuned: SimVQ on, per-level ``out_proj`` after embedding."""
    D = codes.shape[1]
    embed_dim = sd["layers.0.embedding.weight"].shape[-1]
    z_q_latent = np.zeros((codes.shape[0], embed_dim), dtype=np.float32)
    for d in range(D):
        emb = sd[f"layers.{d}.embedding.weight"].numpy().astype(np.float32)
        op = sd[f"layers.{d}.out_proj.weight"].numpy().astype(np.float32)
        q = emb[codes[:, d]] @ op.T
        z_q_latent += q
    w0 = sd["decoder.mlp.0.weight"].numpy().astype(np.float32)
    w2 = sd["decoder.mlp.2.weight"].numpy().astype(np.float32)
    h = z_q_latent @ w0.T
    np.maximum(h, 0.0, out=h)
    z_q = h @ w2.T
    return z_q.astype(np.float32)


def _reconstruct_joint(sd: dict, codes: np.ndarray, **_: object) -> np.ndarray:
    """Joint (frozen/unfrozen) RQ-VAE: ``decoder(Σ_d cb_d[c_d])``."""
    z_q_latent = _rq_sum(sd, prefix="rqvae.rq.codebooks.", codes=codes)
    w = sd["rqvae.decoder.net.0.weight"].numpy().astype(np.float32)
    b = sd["rqvae.decoder.net.0.bias"].numpy().astype(np.float32)
    return z_q_latent @ w.T + b


def _reconstruct_residual(
    sd: dict, codes: np.ndarray, *, residual_base: np.ndarray, base_vecs: np.ndarray
) -> np.ndarray:
    """Residual RQ-VAE: substitute the residual part."""
    z_q_res = _rq_sum(sd, prefix="codebooks.", codes=codes)
    return (base_vecs - residual_base + z_q_res).astype(np.float32)




@dataclass
class FamilySpec:
    name: str
    saved_root: Path
    saved_template: str
    codes_root: Path
    codes_template: str
    reconstruct: Callable[..., np.ndarray]
    notes: str = ""
    extra_loader: Callable[[int], dict] | None = None


def _residual_extra_loader(seed: int) -> dict:
    res_dir = ARTIFACTS_DIR / "user_vectors" / "sasrec_content_residual_seed42"
    result: dict[str, dict[str, np.ndarray]] = {}
    for split in ("val", "test"):
        vecs = np.load(res_dir / f"{split}_vecs.npy").astype(np.float32)
        uids = np.load(res_dir / f"{split}_user_ids.npy").astype(np.int64)
        result[split] = {"residual_base": vecs, "residual_uids": uids}
    return result


FAMILIES: list[FamilySpec] = [
    FamilySpec(
        name="rqvae",
        saved_root=SAVED_DIR,
        saved_template="rqvae_D4_K256_seed{seed}",
        codes_root=ARTIFACTS_DIR / "user_codes",
        codes_template="rqvae_D4_K256_seed{seed}",
        reconstruct=_reconstruct_rqvae,
        notes="canonical RQ-VAE D=4 K=256",
    ),
    FamilySpec(
        name="rkmeans",
        saved_root=REPO_ROOT / "research" / "rkmeans" / "saved",
        saved_template="rkmeans_D4_K256_seed{seed}",
        codes_root=REPO_ROOT / "research" / "rkmeans" / "artifacts" / "user_codes",
        codes_template="rkmeans_D4_K256_seed{seed}",
        reconstruct=_reconstruct_rkmeans,
        notes="RK-Means plain D=4 K=256",
    ),
    FamilySpec(
        name="rkmeans_decorr",
        saved_root=REPO_ROOT / "research" / "rkmeans" / "saved",
        saved_template="rkmeans_decorr_D4_K256_seed{seed}",
        codes_root=REPO_ROOT / "research" / "rkmeans" / "artifacts" / "user_codes",
        codes_template="rkmeans_decorr_D4_K256_seed{seed}",
        reconstruct=_reconstruct_rkmeans_decorr,
        notes="RK-Means decorrelated (per-level ZCA) D=4 K=256",
    ),
    FamilySpec(
        name="hskmeans",
        saved_root=REPO_ROOT / "research" / "hskmeans" / "saved",
        saved_template="hskmeans_B16-8-8_m5_seed{seed}",
        codes_root=REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes",
        codes_template="hskmeans_B16-8-8_m5_seed{seed}",
        reconstruct=_reconstruct_hskmeans,
        notes="HSK-Means B=[16,8,8], leaf centroid",
    ),
    FamilySpec(
        name="whitened",
        saved_root=REPO_ROOT / "research" / "semantic_ids" / "saved",
        saved_template="rqvae_white_D4_K256_seed{seed}",
        codes_root=REPO_ROOT / "research" / "semantic_ids" / "artifacts" / "user_codes",
        codes_template="rqvae_white_D4_K256_seed{seed}",
        reconstruct=_reconstruct_whitened,
        notes="Whitened RQ-VAE D=4 K=256 (input-space reconstruction)",
    ),
    FamilySpec(
        name="tiger",
        saved_root=REPO_ROOT / "research" / "tiger" / "saved",
        saved_template="tiger_user_K256_D3_seed{seed}",
        codes_root=ARTIFACTS_DIR / "user_codes",
        codes_template="tiger_user_K256_D3_seed{seed}",
        reconstruct=_reconstruct_tiger_default,
        notes="TIGER default (STE, embed_dim=32)",
    ),
    FamilySpec(
        name="tiger_tuned",
        saved_root=REPO_ROOT / "research" / "tiger" / "saved",
        saved_template="tiger_user_tuned_K256_D3_seed{seed}",
        codes_root=ARTIFACTS_DIR / "user_codes",
        codes_template="tiger_user_tuned_K256_D3_seed{seed}",
        reconstruct=_reconstruct_tiger_tuned,
        notes="TIGER tuned (Rotation Trick + SimVQ, embed_dim=64)",
    ),
    FamilySpec(
        name="joint",
        saved_root=SAVED_DIR,
        saved_template="rqvae_joint_seed{seed}",
        codes_root=ARTIFACTS_DIR / "user_codes",
        codes_template="rqvae_joint_seed{seed}",
        reconstruct=_reconstruct_joint,
        notes="Joint RQ-VAE, frozen SASRec-ID backbone",
    ),
    FamilySpec(
        name="joint_unfrozen",
        saved_root=SAVED_DIR,
        saved_template="rqvae_joint_unfrozen_seed{seed}",
        codes_root=ARTIFACTS_DIR / "user_codes",
        codes_template="rqvae_joint_unfrozen_seed{seed}",
        reconstruct=_reconstruct_joint,
        notes="Joint RQ-VAE, unfrozen backbone (λ=1.0)",
    ),
    FamilySpec(
        name="residual",
        saved_root=SAVED_DIR,
        saved_template="rqvae_residual_seed{seed}",
        codes_root=ARTIFACTS_DIR / "user_codes",
        codes_template="rqvae_residual_seed{seed}",
        reconstruct=_reconstruct_residual,
        notes="RQ-VAE on residual z_content − A·z_id",
        extra_loader=_residual_extra_loader,
    ),
]




def _load_state_dict(run_path: Path) -> dict:
    state = torch.load(run_path / "model_best.pth", map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        return state["model_state_dict"]
    return state


def _row_shuffle(vecs: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(vecs.shape[0])
    return vecs[perm].copy()


def _pca_k_for_matched_mse(pca_dir: Path, target_mse: float) -> int:
    with open(pca_dir / "reconstruction_errors.json", encoding="utf-8") as f:
        err = json.load(f)
    test_errors = err["test"]
    ks = sorted(int(k) for k in test_errors)
    chosen = ks[-1]
    best_delta = float("inf")
    for k in ks:
        entry = test_errors[str(k)]
        mse = float(entry.get("mse_per_element", entry.get("mse", float("nan"))))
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


def _flat_metrics(metrics) -> dict:
    return {
        f"{m}@{k}": float(v)
        for m, per_k in metrics.items()
        for k, v in per_k.items()
    }




def _align_residual_base(
    content_uids: np.ndarray, residual_base: np.ndarray, residual_uids: np.ndarray
) -> np.ndarray:
    """Align ``residual_base`` so that rows correspond to ``content_uids``"""
    if np.array_equal(content_uids, residual_uids):
        return residual_base
    idx_by_uid = {int(u): i for i, u in enumerate(residual_uids)}
    try:
        indices = np.array([idx_by_uid[int(u)] for u in content_uids], dtype=np.int64)
    except KeyError as exc:  # pragma: no cover — diagnostic only
        raise RuntimeError(
            "Residual user set does not cover SASRec-Content user set — aborting"
        ) from exc
    return residual_base[indices]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split-set", type=str, default="full")
    parser.add_argument(
        "--sasrec-content-run", default="sasrec_content_seed42_mean"
    )
    parser.add_argument(
        "--pca-run", default="pca_on_sasrec_content_seed42_mean"
    )
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        help="Подмножество семейств; по умолчанию — все зарегистрированные.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        help="Какие сплиты оценивать.",
    )
    parser.add_argument(
        "--out-path",
        default=None,
        help="Путь выходного CSV (по умолчанию results/exp_3_8_all.csv).",
    )
    parser.add_argument("--permute-seed-offset", type=int, default=0)
    args = parser.parse_args()

    families = (
        FAMILIES
        if args.families is None
        else [f for f in FAMILIES if f.name in set(args.families)]
    )
    if not families:
        raise SystemExit("No families matched — check --families argument.")

    item_map = load_item_id_map()
    all_rows: list[dict] = []

    content_dir = ARTIFACTS_DIR / "user_vectors" / args.sasrec_content_run
    pca_dir = ARTIFACTS_DIR / "pca" / args.pca_run
    item_matrix = np.load(content_dir / "item_matrix.npy")
    logger.info(
        f"substrate: SASRec-Content={args.sasrec_content_run}, PCA={args.pca_run}"
    )

    split_cache: dict[str, dict] = {}
    for split in args.splits:
        base_vecs = np.load(content_dir / f"{split}_vecs.npy").astype(np.float32)
        uids = np.load(content_dir / f"{split}_user_ids.npy").astype(np.int64)
        targets = build_targets(args.split_set, split, item_map, device="cpu")
        split_cache[split] = {
            "base_vecs": base_vecs,
            "uids": uids,
            "targets": targets,
        }
        metrics, _ = _evaluate(
            uids=uids,
            vecs=base_vecs,
            item_matrix=item_matrix,
            targets=targets,
            metric_names=METRIC_NAMES,
            primary_k=10,
        )
        flat = _flat_metrics(metrics)
        all_rows.append(
            {
                "seed": None,
                "family": "baseline",
                "variant": "baseline",
                "split": split,
                "pca_k_matched": None,
                "tokenizer_mse_test": None,
                **flat,
            }
        )
        logger.info(
            f"  baseline           {split:5s}  "
            f"R@10={flat['recall@10']:.4f} N@10={flat['ndcg@10']:.4f} "
            f"H@10={flat['hitrate@10']:.4f} C@10={flat['coverage@10']:.4f}"
        )

    for seed in args.seeds:
        logger.info(f"=== tokenizer seed {seed} ===")

        for fam in families:
            run_name = fam.saved_template.format(seed=seed)
            codes_name = fam.codes_template.format(seed=seed)
            run_dir = fam.saved_root / run_name
            codes_dir = fam.codes_root / codes_name
            if not (run_dir / "model_best.pth").exists():
                logger.warning(f"  skip {fam.name}: no checkpoint at {run_dir}")
                continue
            if not codes_dir.exists():
                logger.warning(f"  skip {fam.name}: no codes at {codes_dir}")
                continue
            logger.info(f"--- family={fam.name} run={run_name} ---")
            sd = _load_state_dict(run_dir)

            extras_per_split = fam.extra_loader(seed) if fam.extra_loader else {}

            base_test = split_cache["test"]["base_vecs"] if "test" in split_cache else None
            uids_test = split_cache["test"]["uids"] if "test" in split_cache else None
            if base_test is None:
                base_test = np.load(content_dir / "test_vecs.npy").astype(np.float32)
                uids_test = np.load(content_dir / "test_user_ids.npy").astype(np.int64)
            codes_test = np.load(codes_dir / "test_codes.npy").astype(np.int64)
            code_uids_test = np.load(codes_dir / "test_user_ids.npy").astype(np.int64)
            assert np.array_equal(uids_test, code_uids_test), (
                f"[{fam.name}] uid mismatch test: content vs codes"
            )
            recon_kwargs: dict[str, object] = {}
            if fam.name == "residual":
                ex = extras_per_split["test"]
                aligned = _align_residual_base(uids_test, ex["residual_base"], ex["residual_uids"])
                recon_kwargs = {
                    "residual_base": aligned,
                    "base_vecs": base_test,
                }
            z_q_test = fam.reconstruct(sd, codes_test, **recon_kwargs)
            tok_mse_test = float(np.mean((base_test - z_q_test) ** 2))
            pca_k = _pca_k_for_matched_mse(pca_dir, target_mse=tok_mse_test)
            logger.info(
                f"  tokenizer test MSE = {tok_mse_test:.6f}  matched PCA k = {pca_k}"
            )

            for split in args.splits:
                base_vecs = split_cache[split]["base_vecs"]
                uids = split_cache[split]["uids"]
                targets = split_cache[split]["targets"]

                codes = np.load(codes_dir / f"{split}_codes.npy").astype(np.int64)
                code_uids = np.load(codes_dir / f"{split}_user_ids.npy").astype(np.int64)
                assert np.array_equal(uids, code_uids), (
                    f"[{fam.name}] uid mismatch {split}: content vs codes"
                )

                if fam.name == "residual":
                    ex = extras_per_split[split]
                    aligned = _align_residual_base(
                        uids, ex["residual_base"], ex["residual_uids"]
                    )
                    recon_kwargs = {"residual_base": aligned, "base_vecs": base_vecs}
                else:
                    recon_kwargs = {}

                z_q = (
                    z_q_test
                    if split == "test"
                    else fam.reconstruct(sd, codes, **recon_kwargs)
                )
                z_q_permuted = _row_shuffle(
                    z_q,
                    seed + args.permute_seed_offset + {"val": 1000, "test": 2000}[split],
                )
                z_u_pca = _pca_reconstruct(base_vecs, pca_dir, pca_k)

                for variant_name, vecs in (
                    ("z_q", z_q),
                    ("z_q_permuted", z_q_permuted),
                    ("z_u_pca_recon", z_u_pca),
                ):
                    metrics, _ = _evaluate(
                        uids=uids,
                        vecs=vecs,
                        item_matrix=item_matrix,
                        targets=targets,
                        metric_names=METRIC_NAMES,
                        primary_k=10,
                    )
                    flat = _flat_metrics(metrics)
                    all_rows.append(
                        {
                            "seed": seed,
                            "family": fam.name,
                            "variant": variant_name,
                            "split": split,
                            "pca_k_matched": pca_k if variant_name == "z_u_pca_recon" else None,
                            "tokenizer_mse_test": tok_mse_test if variant_name != "z_u_pca_recon" else None,
                            **flat,
                        }
                    )
                    logger.info(
                        f"  {fam.name:15s} {variant_name:13s} {split:5s}  "
                        f"R@10={flat['recall@10']:.4f} N@10={flat['ndcg@10']:.4f} "
                        f"H@10={flat['hitrate@10']:.4f} C@10={flat['coverage@10']:.4f}"
                    )

    out_path = Path(args.out_path) if args.out_path else RESULTS_DIR / "exp_3_8_all.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(all_rows).write_csv(out_path)
    logger.info(f"wrote {out_path}  ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
