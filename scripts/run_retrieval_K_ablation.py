"""Retrieval ablation across RQ-VAE (D, K) configurations."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    ITEM_EMBEDDINGS_PARQUET,
    RESULTS_DIR,
    SAVED_DIR,
    USER_VECTORS_DIR,
    build_targets,
    load_item_id_map,
    load_popularity,
    load_user_ids,
    resolve_split_parquet,
)
from src.metrics import Ranked, calc_metrics  # noqa: E402
from src.retrieval import (  # noqa: E402
    build_prefix_groups,
    build_user_item_matrix,
    knn_neighbors,
    longest_prefix_match,
    rank_by_groups,
    top_k_with_tiebreak,
)
from src.sasrec.dataset import load_user_sequences  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


METRIC_NAMES = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate") for k in (10, 100)]
RUN_PATTERN = re.compile(r"^rqvae_D(\d+)_K(.+?)_seed(\d+)$")


def _ranked_from(uids: np.ndarray, items: np.ndarray, scores: np.ndarray, n_items: int) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(uids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )


def _eval(ranked: Ranked, targets, name_prefix: str = "") -> dict[str, float]:
    metrics = calc_metrics(ranked, targets, METRIC_NAMES, show_progress=False)
    flat: dict[str, float] = {}
    for name, per_k in metrics.items():
        for k, v in per_k.items():
            flat[f"{name_prefix}{name}@{k}"] = float(v)
    return flat


def _load_codebook_matrices(ckpt_path: Path) -> list[np.ndarray]:
    """Read codebook tensors directly from a saved RQ-VAE checkpoint."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = state["model_state_dict"]
    keys = sorted(
        (k for k in sd if k.startswith("codebooks.") and k.endswith(".codebook")),
        key=lambda k: int(k.split(".")[1]),
    )
    return [sd[k].numpy().astype(np.float32) for k in keys]


def _compute_z_q(codes: np.ndarray, codebooks: list[np.ndarray]) -> np.ndarray:
    """``z_q[u] = Σ_d codebook_d[codes[u, d]]`` — exact RQ-VAE reconstruction."""
    n_users, D = codes.shape
    assert len(codebooks) == D, f"codes has D={D} but {len(codebooks)} codebooks given"
    d = codebooks[0].shape[1]
    z_q = np.zeros((n_users, d), dtype=np.float32)
    for d_idx, cb in enumerate(codebooks):
        z_q += cb[codes[:, d_idx]]
    return z_q


def _discover_configs(seeds: list[int]) -> list[tuple[str, int, Path]]:
    """Return ``[(config_tag, seed, run_dir), …]`` for each saved RQ-VAE run."""
    out: list[tuple[str, int, Path]] = []
    for run_dir in sorted(SAVED_DIR.glob("rqvae_D*_K*_seed*")):
        if not (run_dir / "model_best.pth").exists():
            continue
        m = RUN_PATTERN.match(run_dir.name)
        if not m:
            continue
        D, K_tag, seed_s = int(m.group(1)), m.group(2), int(m.group(3))
        if seed_s not in seeds:
            continue
        config_tag = f"D{D}_K{K_tag}"
        out.append((config_tag, seed_s, run_dir))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--knn-k-neighbors", type=int, default=50)
    parser.add_argument("--source-run", default="sasrec_content_seed42_mean")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--out-prefix", default="retrieval_k_ablation")
    args = parser.parse_args()

    item_map = load_item_id_map()
    n_items = item_map.n_items

    train_seqs = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_map
    )
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}
    M = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)

    pop_t = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map)
    fallback_items, fallback_scores = top_k_with_tiebreak(
        pop_t.cpu().numpy().astype(np.int64), k=100
    )

    eval_data: dict[str, dict[str, object]] = {}
    for split in ("val", "test"):
        uids = load_user_ids(args.split_set, split).cpu().numpy().astype(np.int64)
        eval_data[split] = {
            "uids": uids,
            "targets": build_targets(args.split_set, split, item_map, device="cpu"),
        }
    logger.info(f"data: train={M.shape}, val/test cohorts loaded")

    src_dir = USER_VECTORS_DIR / args.source_run
    z_train = np.load(src_dir / "train_vecs.npy").astype(np.float32)
    z_train_uids = np.load(src_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(z_train_uids, train_uids_sorted)

    all_rows: list[dict[str, object]] = []

    for split in ("val", "test"):
        uids = eval_data[split]["uids"]
        z_q = np.load(src_dir / f"{split}_vecs.npy").astype(np.float32)
        neigh = knn_neighbors(
            query_vecs=z_q, train_vecs=z_train, k=args.knn_k_neighbors,
            query_user_ids=uids, train_user_ids=train_uids_sorted,
            exclude_self=True,
        )
        items, scores, n_fb = rank_by_groups(
            query_user_ids=uids, groups=[neigh[i] for i in range(neigh.shape[0])],
            user_item_matrix=M, k=100,
            fallback_top_k=(fallback_items, fallback_scores),
        )
        ranked = _ranked_from(uids, items, scores, n_items)
        flat = _eval(ranked, eval_data[split]["targets"])
        all_rows.append({
            "config_tag": "—",
            "method": "knn_on_z",
            "seed": -1,
            "split": split,
            "k_neighbors": args.knn_k_neighbors,
            "empty_group_fraction": float(n_fb / uids.shape[0]),
            **flat,
        })
        logger.info(
            f"knn_on_z {split}: recall@10={flat['recall@10']:.4f} "
            f"ndcg@10={flat['ndcg@10']:.4f}"
        )
        del ranked
        gc.collect()

    configs = _discover_configs(args.seeds)
    logger.info(f"discovered {len(configs)} (config, seed) runs")
    by_config: dict[str, list[tuple[int, Path]]] = {}
    for tag, seed, rd in configs:
        by_config.setdefault(tag, []).append((seed, rd))

    codes_root = ARTIFACTS_DIR / "user_codes"
    for cfg_tag, seed_runs in by_config.items():
        for seed, run_dir in seed_runs:
            run_name = run_dir.name
            cdir = codes_root / run_name
            train_codes = np.load(cdir / "train_codes.npy").astype(np.int64)
            train_codes_uids = np.load(cdir / "train_user_ids.npy").astype(np.int64)
            assert np.array_equal(train_codes_uids, train_uids_sorted), \
                f"{run_name}: train uid mismatch"

            codebooks = _load_codebook_matrices(run_dir / "model_best.pth")
            assert all(cb.shape[1] == z_train.shape[1] for cb in codebooks), (
                f"{run_name}: codebook d mismatch with z_train"
            )
            z_q_train = _compute_z_q(train_codes, codebooks)

            true_prefix_groups = build_prefix_groups(train_codes, train_uids_sorted)
            rng = np.random.default_rng(seed)
            permuted_codes = train_codes[rng.permutation(train_codes.shape[0])]
            permuted_prefix_groups = build_prefix_groups(permuted_codes, train_uids_sorted)

            for split in ("val", "test"):
                uids = eval_data[split]["uids"]
                split_codes = np.load(cdir / f"{split}_codes.npy").astype(np.int64)
                split_codes_uids = np.load(cdir / f"{split}_user_ids.npy").astype(np.int64)
                assert np.array_equal(split_codes_uids, uids)
                z_q_split = _compute_z_q(split_codes, codebooks)

                groups, levels = longest_prefix_match(
                    query_codes=split_codes, query_user_ids=uids,
                    prefix_groups=true_prefix_groups,
                    train_uid_to_idx=train_uid_to_idx,
                    min_group_size=1,
                )
                items, scores, n_fb = rank_by_groups(
                    query_user_ids=uids, groups=groups, user_item_matrix=M, k=100,
                    fallback_top_k=(fallback_items, fallback_scores),
                )
                ranked = _ranked_from(uids, items, scores, n_items)
                flat = _eval(ranked, eval_data[split]["targets"])
                D_local = split_codes.shape[1]
                hist = np.bincount(levels, minlength=D_local + 1).astype(np.int64)
                row = {
                    "config_tag": cfg_tag, "method": "prefix_match", "seed": seed,
                    "split": split, "k_neighbors": -1,
                    "empty_group_fraction": float(n_fb / uids.shape[0]),
                    "pct_at_full_D": float(hist[D_local] / uids.shape[0]),
                    "pct_at_level_1": float(hist[1] / uids.shape[0]),
                    **flat,
                }
                all_rows.append(row)

                groups_pm, _ = longest_prefix_match(
                    query_codes=split_codes, query_user_ids=uids,
                    prefix_groups=permuted_prefix_groups,
                    train_uid_to_idx=train_uid_to_idx,
                    min_group_size=1,
                )
                items, scores, n_fb_pm = rank_by_groups(
                    query_user_ids=uids, groups=groups_pm, user_item_matrix=M, k=100,
                    fallback_top_k=(fallback_items, fallback_scores),
                )
                ranked = _ranked_from(uids, items, scores, n_items)
                flat = _eval(ranked, eval_data[split]["targets"])
                all_rows.append({
                    "config_tag": cfg_tag, "method": "prefix_match_permuted", "seed": seed,
                    "split": split, "k_neighbors": -1,
                    "empty_group_fraction": float(n_fb_pm / uids.shape[0]),
                    "pct_at_full_D": None, "pct_at_level_1": None,
                    **flat,
                })

                neigh_q = knn_neighbors(
                    query_vecs=z_q_split, train_vecs=z_q_train, k=args.knn_k_neighbors,
                    query_user_ids=uids, train_user_ids=train_uids_sorted,
                    exclude_self=True,
                )
                items, scores, n_fb_q = rank_by_groups(
                    query_user_ids=uids,
                    groups=[neigh_q[i] for i in range(neigh_q.shape[0])],
                    user_item_matrix=M, k=100,
                    fallback_top_k=(fallback_items, fallback_scores),
                )
                ranked = _ranked_from(uids, items, scores, n_items)
                flat = _eval(ranked, eval_data[split]["targets"])
                all_rows.append({
                    "config_tag": cfg_tag, "method": "codebook_knn", "seed": seed,
                    "split": split, "k_neighbors": args.knn_k_neighbors,
                    "empty_group_fraction": float(n_fb_q / uids.shape[0]),
                    "pct_at_full_D": None, "pct_at_level_1": None,
                    **flat,
                })

                logger.info(
                    f"{cfg_tag} seed={seed} {split}: "
                    f"prefix={all_rows[-3]['recall@10']:.4f}  "
                    f"perm={all_rows[-2]['recall@10']:.4f}  "
                    f"cb_knn={all_rows[-1]['recall@10']:.4f}"
                )
                del ranked
                gc.collect()

    df = pl.DataFrame(all_rows)
    out_csv = RESULTS_DIR / f"{args.out_prefix}.csv"
    df.write_csv(out_csv)
    logger.info(f"flat → {out_csv}")

    metric_cols = [c for c in df.columns if c.endswith(("@10", "@100"))]
    agg_exprs = (
        [pl.col(m).mean().alias(f"{m}_mean") for m in metric_cols]
        + [pl.col(m).std(ddof=1).alias(f"{m}_std") for m in metric_cols]
        + [pl.col("empty_group_fraction").mean().alias("empty_frac_mean"),
           pl.col("pct_at_full_D").mean().alias("pct_at_full_D_mean"),
           pl.col("pct_at_level_1").mean().alias("pct_at_level_1_mean"),
           pl.len().alias("n_seeds")]
    )
    summary = (
        df.group_by(["config_tag", "method", "split", "k_neighbors"])
        .agg(*agg_exprs)
        .sort(["split", "method", "config_tag"])
    )
    out_summary = RESULTS_DIR / f"{args.out_prefix}_summary.csv"
    summary.write_csv(out_summary)
    logger.info(f"summary → {out_summary}")

    print("\n=== test/recall@10 by config × method (mean ± std over seeds) ===")
    sub = summary.filter(pl.col("split") == "test").sort(["method", "config_tag"])
    for r in sub.iter_rows(named=True):
        m = r["recall@10_mean"]
        s = r["recall@10_std"]
        s_str = "—" if s is None else f"± {s:.4f}"
        empty = (
            f"  fb={r['empty_frac_mean']:.3f}"
            if r["empty_frac_mean"] is not None and r["empty_frac_mean"] > 0
            else ""
        )
        print(f"  {r['method']:<24}  {r['config_tag']:<22}  {m:.4f} {s_str} (n={r['n_seeds']}){empty}")


if __name__ == "__main__":
    main()
