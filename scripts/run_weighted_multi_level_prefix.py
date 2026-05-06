"""Weighted multi-level prefix scoring."""

from __future__ import annotations

import argparse
import gc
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
    ITEM_EMBEDDINGS_PARQUET,
    RESULTS_DIR,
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
    longest_prefix_match,
    rank_by_groups,
    top_k_with_tiebreak,
    weighted_multi_level_score,
)
from src.sasrec.dataset import load_user_sequences  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


METRIC_NAMES = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate") for k in (10, 100)]

WEIGHTING_SCHEMES: dict[str, np.ndarray] = {
    "uniform":     np.array([1.0, 1.0, 1.0, 1.0]),
    "deeper_lin":  np.array([1.0, 2.0, 3.0, 4.0]),
    "deeper_exp":  np.array([1.0, 2.0, 4.0, 8.0]),
    "broader_lin": np.array([4.0, 3.0, 2.0, 1.0]),
    "broader_exp": np.array([8.0, 4.0, 2.0, 1.0]),
}


def _ranked_from(uids: np.ndarray, items: np.ndarray, scores: np.ndarray, n_items: int) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(uids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )


def _eval(ranked: Ranked, targets) -> dict[str, float]:
    metrics = calc_metrics(ranked, targets, METRIC_NAMES, show_progress=False)
    flat: dict[str, float] = {}
    for name, per_k in metrics.items():
        for k, v in per_k.items():
            flat[f"{name}@{k}"] = float(v)
    return flat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--rqvae-config", default="D4_K256")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--out-prefix", default="retrieval_weighted_prefix")
    parser.add_argument(
        "--no-permuted-control", action="store_true",
        help="Skip the permuted-codes control on the best scheme.",
    )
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

    all_rows: list[dict[str, object]] = []
    codes_root = ARTIFACTS_DIR / "user_codes"

    for seed in args.seeds:
        run_name = f"rqvae_{args.rqvae_config}_seed{seed}"
        cdir = codes_root / run_name
        if not cdir.exists():
            logger.warning(f"skip seed {seed}: {cdir} not found")
            continue

        train_codes = np.load(cdir / "train_codes.npy").astype(np.int64)
        train_codes_uids = np.load(cdir / "train_user_ids.npy").astype(np.int64)
        assert np.array_equal(train_codes_uids, train_uids_sorted)

        true_prefix_groups = build_prefix_groups(train_codes, train_uids_sorted)

        rng = np.random.default_rng(seed)
        permuted_codes = train_codes[rng.permutation(train_codes.shape[0])]
        permuted_prefix_groups = build_prefix_groups(permuted_codes, train_uids_sorted)

        for split in ("val", "test"):
            uids = eval_data[split]["uids"]
            split_codes = np.load(cdir / f"{split}_codes.npy").astype(np.int64)
            split_codes_uids = np.load(cdir / f"{split}_user_ids.npy").astype(np.int64)
            assert np.array_equal(split_codes_uids, uids)

            groups_lp, levels_lp = longest_prefix_match(
                query_codes=split_codes, query_user_ids=uids,
                prefix_groups=true_prefix_groups, train_uid_to_idx=train_uid_to_idx,
                min_group_size=1,
            )
            items, scores, n_fb = rank_by_groups(
                query_user_ids=uids, groups=groups_lp, user_item_matrix=M, k=100,
                fallback_top_k=(fallback_items, fallback_scores),
            )
            ranked = _ranked_from(uids, items, scores, n_items)
            flat = _eval(ranked, eval_data[split]["targets"])
            all_rows.append({
                "scheme": "longest_only", "seed": seed, "split": split,
                "weights": "—",
                "empty_group_fraction": float(n_fb / uids.shape[0]),
                "mean_levels_used": 1.0,
                "permuted_control": False,
                **flat,
            })

            for scheme_name, w in WEIGHTING_SCHEMES.items():
                items, scores, n_fb, n_used = weighted_multi_level_score(
                    query_codes=split_codes, query_user_ids=uids,
                    prefix_groups=true_prefix_groups,
                    user_item_matrix=M, train_uid_to_idx=train_uid_to_idx,
                    weights=w, k=100,
                    fallback_top_k=(fallback_items, fallback_scores),
                    normalize_by_group_size=True,
                )
                ranked = _ranked_from(uids, items, scores, n_items)
                flat = _eval(ranked, eval_data[split]["targets"])
                hit_mask = n_used > 0
                all_rows.append({
                    "scheme": scheme_name, "seed": seed, "split": split,
                    "weights": ",".join(str(x) for x in w.tolist()),
                    "empty_group_fraction": float(n_fb / uids.shape[0]),
                    "mean_levels_used": float(n_used[hit_mask].mean()) if hit_mask.any() else 0.0,
                    "permuted_control": False,
                    **flat,
                })

            logger.info(
                f"seed={seed} {split}: longest={all_rows[-len(WEIGHTING_SCHEMES) - 1]['recall@10']:.4f}, "
                + ", ".join(
                    f"{name}={all_rows[-len(WEIGHTING_SCHEMES) + j]['recall@10']:.4f}"
                    for j, name in enumerate(WEIGHTING_SCHEMES)
                )
            )

            del ranked
            gc.collect()

        if not args.no_permuted_control:
            for split in ("val", "test"):
                uids = eval_data[split]["uids"]
                split_codes = np.load(cdir / f"{split}_codes.npy").astype(np.int64)
                w = WEIGHTING_SCHEMES["uniform"]
                items, scores, n_fb, n_used = weighted_multi_level_score(
                    query_codes=split_codes, query_user_ids=uids,
                    prefix_groups=permuted_prefix_groups,
                    user_item_matrix=M, train_uid_to_idx=train_uid_to_idx,
                    weights=w, k=100,
                    fallback_top_k=(fallback_items, fallback_scores),
                    normalize_by_group_size=True,
                )
                ranked = _ranked_from(uids, items, scores, n_items)
                flat = _eval(ranked, eval_data[split]["targets"])
                hit_mask = n_used > 0
                all_rows.append({
                    "scheme": "uniform_permuted", "seed": seed, "split": split,
                    "weights": ",".join(str(x) for x in w.tolist()),
                    "empty_group_fraction": float(n_fb / uids.shape[0]),
                    "mean_levels_used": float(n_used[hit_mask].mean()) if hit_mask.any() else 0.0,
                    "permuted_control": True,
                    **flat,
                })
                del ranked
                gc.collect()

    df = pl.DataFrame(all_rows)
    out_csv = RESULTS_DIR / f"{args.out_prefix}.csv"
    df.write_csv(out_csv)
    logger.info(f"flat → {out_csv}")

    metric_cols = [c for c in df.columns if c.endswith(("@10", "@100"))]
    summary = (
        df.group_by(["scheme", "split", "permuted_control"])
        .agg(
            *(pl.col(m).mean().alias(f"{m}_mean") for m in metric_cols),
            *(pl.col(m).std(ddof=1).alias(f"{m}_std") for m in metric_cols),
            pl.col("empty_group_fraction").mean().alias("empty_frac_mean"),
            pl.col("mean_levels_used").mean().alias("mean_levels_used_avg"),
            pl.len().alias("n_seeds"),
        )
        .sort(["split", "scheme"])
    )
    out_summary = RESULTS_DIR / f"{args.out_prefix}_summary.csv"
    summary.write_csv(out_summary)
    logger.info(f"summary → {out_summary}")

    print("\n=== test/Recall@10 by weighting scheme (mean ± std over 3 seeds) ===")
    sub = summary.filter(pl.col("split") == "test").sort("recall@10_mean", descending=True)
    for r in sub.iter_rows(named=True):
        std = "—" if r["recall@10_std"] is None else f"± {r['recall@10_std']:.4f}"
        ctrl = " [permuted control]" if r["permuted_control"] else ""
        print(
            f"  {r['scheme']:<22}  recall@10={r['recall@10_mean']:.4f} {std}  "
            f"ndcg@10={r['ndcg@10_mean']:.4f}  "
            f"hr@10={r['hitrate@10_mean']:.4f}  "
            f"avg_levels={r['mean_levels_used_avg']:.2f}{ctrl}"
        )


if __name__ == "__main__":
    main()
