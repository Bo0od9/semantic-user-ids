"""Run retrieval verification: full-match, permuted, kNN and popularity."""

from __future__ import annotations

import argparse
import gc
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
from src.metrics import Ranked, Targets, calc_metrics, per_user_primary  # noqa: E402
from src.retrieval import (  # noqa: E402
    build_code_groups,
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


METRIC_NAMES = [f"{m}@{k}" for m in ("recall", "ndcg", "hitrate", "coverage") for k in (10, 100)]


def _ranked_from(
    user_ids: np.ndarray,
    items: np.ndarray,
    scores: np.ndarray,
    n_items: int,
) -> Ranked:
    return Ranked(
        user_ids=torch.from_numpy(user_ids.astype(np.int64)),
        item_ids=torch.from_numpy(items.astype(np.int64)),
        scores=torch.from_numpy(scores.astype(np.float32)),
        num_item_ids=int(n_items),
    )


def _eval_ranked(ranked: Ranked, targets: Targets) -> dict[str, dict[int, float]]:
    return calc_metrics(ranked, targets, METRIC_NAMES, show_progress=False)


def _matched_only_metrics(
    ranked: Ranked,
    targets: Targets,
    matched_mask: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    """Per-user Recall/NDCG @ k averaged only over queries with non-empty group."""
    pu = per_user_primary(ranked, targets, k=k, show_progress=False)
    recall = pu["recall"].numpy().astype(np.float64)
    ndcg = pu["ndcg"].numpy().astype(np.float64)
    n_matched = int(matched_mask.sum())
    if n_matched == 0:
        return {f"recall@{k}_matched": float("nan"),
                f"ndcg@{k}_matched": float("nan"),
                "n_matched": 0}
    return {
        f"recall@{k}_matched": float(recall[matched_mask].mean()),
        f"ndcg@{k}_matched": float(ndcg[matched_mask].mean()),
        "n_matched": n_matched,
    }


def _flatten(metrics: dict[str, dict[int, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, per_k in metrics.items():
        for k, v in per_k.items():
            out[f"{name}@{k}"] = float(v)
    return out


def _make_rows(
    method: str,
    seed: int | None,
    split: str,
    metrics: dict[str, dict[int, float]],
    extra: dict[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, per_k in metrics.items():
        for k, v in per_k.items():
            rows.append({
                "method": method,
                "seed": seed if seed is not None else -1,
                "split": split,
                "metric": name,
                "k": int(k),
                "value": float(v),
                **extra,
            })
    return rows


def _read_mostpop_metrics() -> dict[str, dict[str, dict[int, float]]] | None:
    """If §0 already produced MostPop metrics, reuse them — same code path."""
    path = SAVED_DIR / "mostpop" / "metrics.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    out: dict[str, dict[str, dict[int, float]]] = {}
    for split in ("val", "test"):
        if split not in m:
            continue
        out[split] = {name: {int(kk): float(vv) for kk, vv in per_k.items()}
                      for name, per_k in m[split].items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rqvae-config", default="D4_K256",
                        help="RQ-VAE (D, K) tag — used to find saved/rqvae_<tag>_seed*.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--k-neighbors", type=int, default=50,
                        help="Number of train neighbors for §2.5 kNN.")
    parser.add_argument("--source-run", default="sasrec_content_seed42_mean",
                        help="Canonical SASRec-Content run providing z_u^content for kNN.")
    parser.add_argument("--split-set", default="full")
    parser.add_argument("--out-prefix", default="retrieval")
    parser.add_argument(
        "--min-group-size", type=int, default=1,
        help="Min train users in a prefix group before falling through to k-1 (longest-prefix mode).",
    )
    args = parser.parse_args()

    item_map = load_item_id_map()
    n_items = item_map.n_items
    logger.info(f"item catalog: n_items={n_items}")

    train_seqs = load_user_sequences(
        [resolve_split_parquet(args.split_set, "train")], item_map
    )
    train_uids_sorted = np.asarray(sorted(train_seqs.keys()), dtype=np.int64)
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_uids_sorted)}
    M = build_user_item_matrix(train_seqs, train_uids_sorted, n_items)
    logger.info(f"user-item matrix: shape={M.shape}, nnz={M.nnz}, "
                f"avg items/user={M.nnz / M.shape[0]:.0f}")

    pop_t = load_popularity(ITEM_EMBEDDINGS_PARQUET, item_map)
    pop_np = pop_t.cpu().numpy().astype(np.int64)
    fallback_items, fallback_scores = top_k_with_tiebreak(pop_np, k=100)
    logger.info(f"MostPop top-K precomputed (fallback for empty groups)")

    eval: dict[str, dict[str, object]] = {}
    for split in ("val", "test"):
        uids = load_user_ids(args.split_set, split).cpu().numpy().astype(np.int64)
        tgt = build_targets(args.split_set, split, item_map, device="cpu")
        eval[split] = {"uids": uids, "targets": tgt}
        logger.info(f"{split}: n_query={uids.shape[0]}, target users={len(tgt)}")

    src_dir = USER_VECTORS_DIR / args.source_run
    z_train = np.load(src_dir / "train_vecs.npy").astype(np.float32)
    z_train_uids = np.load(src_dir / "train_user_ids.npy").astype(np.int64)
    assert np.array_equal(z_train_uids, train_uids_sorted), (
        "z_u^content train uids must match train sequences uids"
    )

    all_rows: list[dict[str, object]] = []

    mostpop_metrics = _read_mostpop_metrics()
    if mostpop_metrics is not None:
        logger.info("MostPop: reusing saved/mostpop/metrics.json (§0 baseline)")
        for split in ("val", "test"):
            all_rows.extend(_make_rows(
                method="popularity", seed=None, split=split,
                metrics=mostpop_metrics[split],
                extra={
                    "empty_group_fraction": 0.0, "k_neighbors": -1, "rqvae_config": "—",
                    "recall_at_10_matched_only": float(mostpop_metrics[split]["recall"][10]),
                    "ndcg_at_10_matched_only": float(mostpop_metrics[split]["ndcg"][10]),
                    "n_matched_queries": int(eval[split]["uids"].shape[0]),
                },
            ))
    else:
        logger.warning("saved/mostpop/metrics.json not found; recomputing")
        for split in ("val", "test"):
            uids = eval[split]["uids"]
            n_q = uids.shape[0]
            items = np.tile(fallback_items, (n_q, 1))
            scores = np.tile(fallback_scores, (n_q, 1))
            ranked = _ranked_from(uids, items, scores, n_items)
            metrics = _eval_ranked(ranked, eval[split]["targets"])
            all_rows.extend(_make_rows(
                method="popularity", seed=None, split=split, metrics=metrics,
                extra={"empty_group_fraction": 0.0, "k_neighbors": -1, "rqvae_config": "—"},
            ))

    for split in ("val", "test"):
        uids = eval[split]["uids"]
        z_q = np.load(src_dir / f"{split}_vecs.npy").astype(np.float32)
        q_uids = np.load(src_dir / f"{split}_user_ids.npy").astype(np.int64)
        assert np.array_equal(q_uids, uids), f"{split}: query uids mismatch"
        neigh = knn_neighbors(
            query_vecs=z_q, train_vecs=z_train, k=args.k_neighbors,
            query_user_ids=q_uids, train_user_ids=train_uids_sorted,
            exclude_self=True,
        )
        groups = [neigh[i] for i in range(neigh.shape[0])]
        items, scores, n_fb = rank_by_groups(
            query_user_ids=uids, groups=groups, user_item_matrix=M, k=100,
            fallback_top_k=(fallback_items, fallback_scores),
        )
        ranked = _ranked_from(uids, items, scores, n_items)
        metrics = _eval_ranked(ranked, eval[split]["targets"])
        all_rows.extend(_make_rows(
            method="knn", seed=None, split=split, metrics=metrics,
            extra={
                "empty_group_fraction": float(n_fb / uids.shape[0]),
                "k_neighbors": int(args.k_neighbors),
                "rqvae_config": "—",
                "recall_at_10_matched_only": float(metrics["recall"][10]),
                "ndcg_at_10_matched_only": float(metrics["ndcg"][10]),
                "n_matched_queries": int(uids.shape[0]),
            },
        ))
        logger.info(
            f"knn {split}: recall@10={metrics['recall'][10]:.4f} "
            f"ndcg@10={metrics['ndcg'][10]:.4f} fb_frac={n_fb / uids.shape[0]:.4f}"
        )

    codes_root = ARTIFACTS_DIR / "user_codes"
    for seed in args.seeds:
        run_name = f"rqvae_{args.rqvae_config}_seed{seed}"
        cdir = codes_root / run_name
        if not cdir.exists():
            logger.warning(f"skip seed {seed}: {cdir} not found")
            continue

        train_codes = np.load(cdir / "train_codes.npy").astype(np.int64)
        train_codes_uids = np.load(cdir / "train_user_ids.npy").astype(np.int64)
        assert np.array_equal(train_codes_uids, train_uids_sorted), (
            f"seed {seed}: code train uids mismatch"
        )
        true_groups = build_code_groups(train_codes, train_uids_sorted)
        true_prefix_groups = build_prefix_groups(train_codes, train_uids_sorted)
        logger.info(
            f"seed {seed}: n_unique_codes(train)={len(true_groups)}, "
            f"avg group size={np.mean([g.size for g in true_groups.values()]):.2f}, "
            f"max group size={max(g.size for g in true_groups.values())}; "
            f"prefix-1 unique={len(true_prefix_groups[1])}, "
            f"prefix-2 unique={len(true_prefix_groups[2])}, "
            f"prefix-3 unique={len(true_prefix_groups[3])}"
        )

        rng = np.random.default_rng(seed)
        perm = rng.permutation(train_codes.shape[0])
        permuted_codes = train_codes[perm]
        permuted_groups = build_code_groups(permuted_codes, train_uids_sorted)
        permuted_prefix_groups = build_prefix_groups(permuted_codes, train_uids_sorted)

        for split in ("val", "test"):
            uids = eval[split]["uids"]
            split_codes = np.load(cdir / f"{split}_codes.npy").astype(np.int64)
            split_codes_uids = np.load(cdir / f"{split}_user_ids.npy").astype(np.int64)
            assert np.array_equal(split_codes_uids, uids), (
                f"seed {seed} {split}: code uids mismatch"
            )

            def _drop_self(group: np.ndarray, q_uid: int) -> np.ndarray:
                self_idx = train_uid_to_idx.get(q_uid)
                if self_idx is None or group.size == 0:
                    return group
                return group[group != self_idx]

            groups_fm = [
                _drop_self(
                    true_groups.get(tuple(int(x) for x in split_codes[i]),
                                    np.array([], dtype=np.int64)),
                    int(uids[i]),
                )
                for i in range(split_codes.shape[0])
            ]
            matched_mask_fm = np.asarray([g.size > 0 for g in groups_fm], dtype=bool)
            items, scores, n_fb = rank_by_groups(
                query_user_ids=uids, groups=groups_fm, user_item_matrix=M, k=100,
                fallback_top_k=(fallback_items, fallback_scores),
            )
            ranked = _ranked_from(uids, items, scores, n_items)
            metrics = _eval_ranked(ranked, eval[split]["targets"])
            mo = _matched_only_metrics(ranked, eval[split]["targets"], matched_mask_fm, k=10)
            all_rows.extend(_make_rows(
                method="full_match", seed=seed, split=split, metrics=metrics,
                extra={
                    "empty_group_fraction": float(n_fb / uids.shape[0]),
                    "k_neighbors": -1,
                    "rqvae_config": args.rqvae_config,
                    "recall_at_10_matched_only": mo["recall@10_matched"],
                    "ndcg_at_10_matched_only": mo["ndcg@10_matched"],
                    "n_matched_queries": mo["n_matched"],
                },
            ))
            logger.info(
                f"full_match seed={seed} {split}: recall@10={metrics['recall'][10]:.4f} "
                f"ndcg@10={metrics['ndcg'][10]:.4f} fb_frac={n_fb / uids.shape[0]:.4f} "
                f"matched_only_recall@10={mo['recall@10_matched']:.4f} (n={mo['n_matched']})"
            )

            groups_pm = [
                _drop_self(
                    permuted_groups.get(tuple(int(x) for x in split_codes[i]),
                                        np.array([], dtype=np.int64)),
                    int(uids[i]),
                )
                for i in range(split_codes.shape[0])
            ]
            matched_mask_pm = np.asarray([g.size > 0 for g in groups_pm], dtype=bool)
            items, scores, n_fb = rank_by_groups(
                query_user_ids=uids, groups=groups_pm, user_item_matrix=M, k=100,
                fallback_top_k=(fallback_items, fallback_scores),
            )
            ranked = _ranked_from(uids, items, scores, n_items)
            metrics = _eval_ranked(ranked, eval[split]["targets"])
            mo = _matched_only_metrics(ranked, eval[split]["targets"], matched_mask_pm, k=10)
            all_rows.extend(_make_rows(
                method="permuted", seed=seed, split=split, metrics=metrics,
                extra={
                    "empty_group_fraction": float(n_fb / uids.shape[0]),
                    "k_neighbors": -1,
                    "rqvae_config": args.rqvae_config,
                    "recall_at_10_matched_only": mo["recall@10_matched"],
                    "ndcg_at_10_matched_only": mo["ndcg@10_matched"],
                    "n_matched_queries": mo["n_matched"],
                },
            ))
            logger.info(
                f"permuted  seed={seed} {split}: recall@10={metrics['recall'][10]:.4f} "
                f"ndcg@10={metrics['ndcg'][10]:.4f} fb_frac={n_fb / uids.shape[0]:.4f} "
                f"matched_only_recall@10={mo['recall@10_matched']:.4f} (n={mo['n_matched']})"
            )

            for label, prefix_groups in (
                ("prefix_match", true_prefix_groups),
                ("prefix_match_permuted", permuted_prefix_groups),
            ):
                groups_pf, levels_pf = longest_prefix_match(
                    query_codes=split_codes, query_user_ids=uids,
                    prefix_groups=prefix_groups, train_uid_to_idx=train_uid_to_idx,
                    min_group_size=int(args.min_group_size),
                )
                matched_mask_pf = levels_pf > 0
                items, scores, n_fb = rank_by_groups(
                    query_user_ids=uids, groups=groups_pf, user_item_matrix=M, k=100,
                    fallback_top_k=(fallback_items, fallback_scores),
                )
                ranked = _ranked_from(uids, items, scores, n_items)
                metrics = _eval_ranked(ranked, eval[split]["targets"])
                mo = _matched_only_metrics(ranked, eval[split]["targets"], matched_mask_pf, k=10)
                D = split_codes.shape[1]
                hist = np.bincount(levels_pf, minlength=D + 1)
                hist_pct = hist / max(uids.shape[0], 1)
                extras = {
                    "empty_group_fraction": float(n_fb / uids.shape[0]),
                    "k_neighbors": -1,
                    "rqvae_config": args.rqvae_config,
                    "recall_at_10_matched_only": mo["recall@10_matched"],
                    "ndcg_at_10_matched_only": mo["ndcg@10_matched"],
                    "n_matched_queries": mo["n_matched"],
                    "mean_match_level": float(levels_pf[matched_mask_pf].mean())
                                        if matched_mask_pf.any() else float("nan"),
                    "pct_at_full_D": float(hist_pct[D]),
                    "min_group_size": int(args.min_group_size),
                }
                for k in range(D + 1):
                    extras[f"pct_at_level_{k}"] = float(hist_pct[k])
                all_rows.extend(_make_rows(
                    method=label, seed=seed, split=split, metrics=metrics,
                    extra=extras,
                ))
                logger.info(
                    f"{label} seed={seed} {split}: recall@10={metrics['recall'][10]:.4f} "
                    f"ndcg@10={metrics['ndcg'][10]:.4f} "
                    f"hist=[{','.join(str(int(x)) for x in hist[::-1])}] "
                    f"fb_frac={n_fb / uids.shape[0]:.4f} "
                    f"mo_recall@10={mo['recall@10_matched']:.4f} (n={mo['n_matched']})"
                )

            del ranked
            gc.collect()

    df = pl.DataFrame(all_rows)
    out_csv = RESULTS_DIR / f"{args.out_prefix}.csv"
    df.write_csv(out_csv)
    logger.info(f"flat → {out_csv}")

    summary = (
        df.group_by(["method", "split", "metric", "k", "rqvae_config"])
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").std(ddof=1).alias("std"),
            pl.col("empty_group_fraction").mean().alias("empty_frac_mean"),
            pl.col("recall_at_10_matched_only").mean().alias("recall_at_10_matched_only_mean"),
            pl.col("ndcg_at_10_matched_only").mean().alias("ndcg_at_10_matched_only_mean"),
            pl.col("n_matched_queries").mean().alias("n_matched_queries_mean"),
            pl.len().alias("n_seeds"),
        )
        .sort(["split", "method", "metric", "k"])
    )
    out_summary = RESULTS_DIR / f"{args.out_prefix}_summary.csv"
    summary.write_csv(out_summary)
    logger.info(f"summary → {out_summary}")

    print("\n=== Retrieval methods on test (mean over seeds) ===")
    for name, k in [("recall", 10), ("ndcg", 10), ("hitrate", 10), ("recall", 100)]:
        sub = summary.filter(
            (pl.col("split") == "test") & (pl.col("metric") == name) & (pl.col("k") == k)
        )
        print(f"\n  test/{name}@{k}:")
        for r in sub.iter_rows(named=True):
            std = "—" if r["std"] is None else f"± {r['std']:.4f}"
            fb = (
                f"  fb_frac={r['empty_frac_mean']:.3f}"
                if r["empty_frac_mean"] is not None and r["empty_frac_mean"] > 0
                else ""
            )
            print(f"    {r['method']:<12}  {r['mean']:.4f} {std} (n={r['n_seeds']}){fb}")

    print("\n=== Matched-only Recall@10 / NDCG@10 (test, mean over seeds) ===")
    sub = summary.filter(
        (pl.col("split") == "test") & (pl.col("metric") == "recall") & (pl.col("k") == 10)
    )
    for r in sub.iter_rows(named=True):
        n = r["n_matched_queries_mean"]
        rec_mo = r["recall_at_10_matched_only_mean"]
        ndcg_mo = r["ndcg_at_10_matched_only_mean"]
        print(
            f"    {r['method']:<12}  recall_mo={rec_mo:.4f}  ndcg_mo={ndcg_mo:.4f}  "
            f"n_matched={int(n) if n is not None else 0}"
        )


if __name__ == "__main__":
    main()
