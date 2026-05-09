"""Paired Wilcoxon and aggregate-consistency statistics for hybrid candidate generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.stats.paired import holm_pvalues, paired_family_report  # noqa: E402

SOURCE_PAIRS = {
    "global_pop+compat":     ("global_pop", "compat_prefix_pop_real"),
    "hsk_prefix3+compat":    ("hsk_prefix3_distinct_real", "compat_prefix_pop_real"),
    "continuous_knn+compat": ("continuous_knn", "compat_prefix_pop_real"),
}


def _hybrid_gen_name(pair_name: str, K1: int, K2: int) -> str:
    """Reconstruct hybrid generator name as written by run_hybrid_candidate_generation.py."""
    return f"hybrid_{pair_name}_K{K1}_K{K2}"


def _per_uid_mean(df: pl.DataFrame, generator: str, M: int, split: str, metric: str) -> pd.DataFrame:
    """Return DataFrame indexed by uid with single column = per-user mean across seeds."""
    sub = (
        df.filter(
            (pl.col("generator") == generator)
            & (pl.col("M") == M)
            & (pl.col("split") == split)
        )
        .select(["uid", metric])
        .group_by("uid")
        .agg(pl.col(metric).mean().alias(metric))
        .sort("uid")
    )
    pdf = sub.to_pandas().set_index("uid")
    return pdf


def _strongest_pure(
    primary_csv: pl.DataFrame,
    pair_name: str,
    a_name: str,
    b_name: str,
    metric_col_mean: str,
) -> str:
    """Pick the pure generator name with the highest val mean of metric."""
    pool = list({a_name, b_name, "global_pop"})
    val_rows = (
        primary_csv
        .filter(pl.col("split") == "val")
        .filter(pl.col("pair_name").str.starts_with("pure_"))
    )
    pool_df = val_rows.filter(pl.col("generator").is_in(pool))
    if pool_df.is_empty():
        raise RuntimeError(f"no pure rows for pool {pool} in primary CSV")
    best = pool_df.sort(metric_col_mean, descending=True).select("generator").row(0)[0]
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--seen-policy", choices=["keep_seen", "exclude_seen"], required=True)
    ap.add_argument("--M", type=int, default=1000)
    ap.add_argument("--split", default="test")
    ap.add_argument("--metric-acc", default="ndcg@10")
    ap.add_argument("--metric-cov-mean-col", default="rerank_coverage@10_mean")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--acc-threshold", type=float, default=0.005,
                    help="Non-inferiority threshold for NDCG@10 (default 0.005).")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--cumulative-family-size", type=int, default=57,
                    help="Cumulative pre-reg family size = 51 (sprint7 base) + 6 (this run).")
    args = ap.parse_args()

    out_csv = args.out_csv or f"stats_hybrid_candidate_generation_{args.seen_policy}.csv"

    sub_root = SAVED_DIR / f"hybrid_candidate_generation_{args.seen_policy}"
    primary_csv_path = RESULTS_DIR / f"hybrid_candidate_generation_{args.seen_policy}.csv"
    full_grid_csv_path = RESULTS_DIR / f"hybrid_candidate_generation_{args.seen_policy}_full_grid.csv"
    if not primary_csv_path.exists():
        raise SystemExit(f"missing {primary_csv_path}; run aggregator first")
    primary_csv = pl.read_csv(primary_csv_path, infer_schema_length=10000)
    full_grid_csv = pl.read_csv(full_grid_csv_path, infer_schema_length=10000) if full_grid_csv_path.exists() else primary_csv

    frames = []
    for seed in args.seeds:
        p = sub_root / f"seed{seed}" / "per_user.parquet"
        if not p.exists():
            print(f"[skip] missing {p}")
            continue
        df = pl.read_parquet(p).with_columns(pl.lit(seed).alias("seed"))
        frames.append(df)
    if not frames:
        raise SystemExit(f"no per_user.parquet under {sub_root}")
    per_user = pl.concat(frames, how="diagonal_relaxed")
    print(f"loaded {per_user.shape[0]} per-user rows from seeds {args.seeds}")

    rows: list[dict[str, object]] = []
    acc_comparisons: list[tuple[str, np.ndarray, np.ndarray]] = []
    acc_meta: dict[str, dict[str, object]] = {}

    for pair_name, (a_name, b_name) in SOURCE_PAIRS.items():
        val_best_rows = primary_csv.filter(
            (pl.col("pair_name") == pair_name)
            & (pl.col("split") == "val")
            & (pl.col("M") == args.M)
        )
        if val_best_rows.is_empty():
            print(f"[skip] no val-best row in primary CSV for pair={pair_name}")
            continue
        K1_star = int(val_best_rows["K1_selected_on_val"].first() or val_best_rows["K1"].first())
        K2_star = int(val_best_rows["K2_selected_on_val"].first() or val_best_rows["K2"].first())
        hybrid_gname = _hybrid_gen_name(pair_name, K1_star, K2_star)

        strongest_acc = _strongest_pure(primary_csv, pair_name, a_name, b_name,
                                        metric_col_mean="rerank_ndcg@10_mean")

        hybrid_pdf = _per_uid_mean(per_user, hybrid_gname, args.M, args.split, args.metric_acc)
        ctrl_pdf = _per_uid_mean(per_user, strongest_acc, args.M, args.split, args.metric_acc)
        if hybrid_pdf.empty or ctrl_pdf.empty:
            print(f"[skip] missing per-user data for {hybrid_gname} or {strongest_acc}")
            continue
        common = hybrid_pdf.index.intersection(ctrl_pdf.index)
        if len(common) == 0:
            print(f"[skip] no common uids for {hybrid_gname} vs {strongest_acc}")
            continue
        h_arr = hybrid_pdf.loc[common, args.metric_acc].to_numpy(dtype=np.float64)
        c_arr = ctrl_pdf.loc[common, args.metric_acc].to_numpy(dtype=np.float64)
        comparison_id = f"F8_H_hybrid_acc_{pair_name}_{args.seen_policy}"
        acc_comparisons.append((comparison_id, h_arr, c_arr))
        acc_meta[comparison_id] = {
            "pair_name": pair_name,
            "source_a": a_name,
            "source_b": b_name,
            "K1_selected": K1_star,
            "K2_selected": K2_star,
            "treatment_variant": f"{hybrid_gname}_{args.seen_policy}",
            "control_variant": f"{strongest_acc}_{args.seen_policy}",
            "strongest_pure": strongest_acc,
        }

    if acc_comparisons:
        acc_df = paired_family_report(
            acc_comparisons,
            alpha=args.alpha,
            correction="holm",
            n_bootstrap=args.n_bootstrap,
            seed=0,
            alternative="two-sided",
        )
        per_seed_signs: dict[str, list[int]] = {}
        for comp_id, h_arr, c_arr in acc_comparisons:
            meta = acc_meta[comp_id]
            hybrid_gname = _hybrid_gen_name(meta["pair_name"], meta["K1_selected"], meta["K2_selected"])
            seed_signs: list[int] = []
            for seed in args.seeds:
                h_seed = (
                    per_user
                    .filter(
                        (pl.col("generator") == hybrid_gname)
                        & (pl.col("M") == args.M)
                        & (pl.col("split") == args.split)
                        & (pl.col("seed") == seed)
                    )
                    .select(["uid", args.metric_acc])
                    .sort("uid")
                    .to_pandas().set_index("uid")
                )
                c_seed = (
                    per_user
                    .filter(
                        (pl.col("generator") == meta["strongest_pure"])
                        & (pl.col("M") == args.M)
                        & (pl.col("split") == args.split)
                        & (pl.col("seed") == seed)
                    )
                    .select(["uid", args.metric_acc])
                    .sort("uid")
                    .to_pandas().set_index("uid")
                )
                if h_seed.empty or c_seed.empty:
                    seed_signs.append(0)
                    continue
                common_s = h_seed.index.intersection(c_seed.index)
                d = (h_seed.loc[common_s, args.metric_acc].values
                     - c_seed.loc[common_s, args.metric_acc].values).mean()
                seed_signs.append(1 if d > -args.acc_threshold else 0)
            per_seed_signs[comp_id] = seed_signs

        for _, r in acc_df.iterrows():
            comp_id = r["name"]
            meta = acc_meta[comp_id]
            seed_signs = per_seed_signs[comp_id]
            mean_delta = float(r["mean_delta"])
            ci_lo = float(r["ci_lo"])
            ci_hi = float(r["ci_hi"])
            non_inf_pass = (
                ci_lo > -args.acc_threshold
                and mean_delta > -args.acc_threshold
                and sum(seed_signs) == len(seed_signs)
            )
            superiority_pass = (
                mean_delta > 0
                and ci_lo > 0
                and float(r["p_adj"]) < args.alpha
                and sum(seed_signs) == len(seed_signs)
            )
            rows.append({
                "family": "F8_acc_primary",
                "comparison_id": comp_id,
                "endpoint_type": "non_inferiority_acc",
                "pair_name": meta["pair_name"],
                "source_a": meta["source_a"],
                "source_b": meta["source_b"],
                "K1_selected": meta["K1_selected"],
                "K2_selected": meta["K2_selected"],
                "treatment_variant": meta["treatment_variant"],
                "control_variant": meta["control_variant"],
                "strongest_pure": meta["strongest_pure"],
                "M": args.M,
                "split": args.split,
                "metric": args.metric_acc,
                "effective_seen_policy": args.seen_policy,
                "n_paired": int(r["n"]),
                "mean_delta": mean_delta,
                "median_delta": float(r["median_delta"]),
                "frac_improved": float(r["frac_improved"]),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "cohens_dz": float(r["cohens_dz"]),
                "sign_seeds_positive": int(sum(seed_signs)),
                "n_seeds": len(seed_signs),
                "p_raw": float(r["p_raw"]),
                "p_adj_holm_localfamily3": float(r["p_adj"]),
                "reject_localfamily3": bool(r["reject"]),
                "acc_threshold": args.acc_threshold,
                "pass_non_inferiority": bool(non_inf_pass),
                "pass_superiority": bool(superiority_pass),
            })

    seed_summaries: list[pl.DataFrame] = []
    for seed in args.seeds:
        p = sub_root / f"seed{seed}" / "summary.csv"
        if not p.exists():
            continue
        seed_summaries.append(pl.read_csv(p))
    seed_df = pl.concat(seed_summaries, how="diagonal_relaxed") if seed_summaries else None

    for pair_name, (a_name, b_name) in SOURCE_PAIRS.items():
        val_best_rows = primary_csv.filter(
            (pl.col("pair_name") == pair_name)
            & (pl.col("split") == "val")
            & (pl.col("M") == args.M)
        )
        if val_best_rows.is_empty():
            continue
        K1_star = int(val_best_rows["K1_selected_on_val"].first() or val_best_rows["K1"].first())
        K2_star = int(val_best_rows["K2_selected_on_val"].first() or val_best_rows["K2"].first())
        hybrid_gname = _hybrid_gen_name(pair_name, K1_star, K2_star)
        strongest_cov = _strongest_pure(primary_csv, pair_name, a_name, b_name,
                                        metric_col_mean="rerank_ndcg@10_mean")

        if seed_df is None:
            print(f"[skip cov] no per-seed summaries for pair={pair_name}")
            continue
        hyb_row = primary_csv.filter(
            (pl.col("generator") == hybrid_gname)
            & (pl.col("split") == args.split)
            & (pl.col("M") == args.M)
        )
        ctrl_row = primary_csv.filter(
            (pl.col("generator") == strongest_cov)
            & (pl.col("split") == args.split)
            & (pl.col("M") == args.M)
        )
        if hyb_row.is_empty() or ctrl_row.is_empty():
            print(f"[skip cov] missing primary rows for {hybrid_gname} or {strongest_cov}")
            continue
        hyb_cov_mean = float(hyb_row["rerank_coverage@10_mean"].first())
        ctrl_cov_mean = float(ctrl_row["rerank_coverage@10_mean"].first())
        mean_delta_cov = hyb_cov_mean - ctrl_cov_mean

        seed_signs: list[int] = []
        per_seed_deltas: list[float] = []
        for seed in args.seeds:
            h_s = seed_df.filter(
                (pl.col("seed") == seed)
                & (pl.col("generator") == hybrid_gname)
                & (pl.col("split") == args.split)
                & (pl.col("M") == args.M)
            )
            c_s = seed_df.filter(
                (pl.col("seed") == seed)
                & (pl.col("generator") == strongest_cov)
                & (pl.col("split") == args.split)
                & (pl.col("M") == args.M)
            )
            if h_s.is_empty() or c_s.is_empty():
                seed_signs.append(0)
                per_seed_deltas.append(float("nan"))
                continue
            d = float(h_s["rerank_coverage@10"].first()) - float(c_s["rerank_coverage@10"].first())
            per_seed_deltas.append(d)
            seed_signs.append(1 if d > 0 else 0)

        cov_pass = (mean_delta_cov > 0) and (sum(seed_signs) == len(seed_signs))
        rows.append({
            "family": "F8_cov_aggregate",
            "comparison_id": f"F8_H_hybrid_cov_{pair_name}_{args.seen_policy}",
            "endpoint_type": "superiority_cov_aggregate",
            "pair_name": pair_name,
            "source_a": a_name,
            "source_b": b_name,
            "K1_selected": K1_star,
            "K2_selected": K2_star,
            "treatment_variant": f"{hybrid_gname}_{args.seen_policy}",
            "control_variant": f"{strongest_cov}_{args.seen_policy}",
            "strongest_pure": strongest_cov,
            "M": args.M,
            "split": args.split,
            "metric": "rerank_coverage@10",
            "effective_seen_policy": args.seen_policy,
            "n_paired": None,
            "mean_delta": mean_delta_cov,
            "median_delta": float(np.nanmedian(per_seed_deltas)) if per_seed_deltas else None,
            "frac_improved": None,
            "ci_lo": None,
            "ci_hi": None,
            "cohens_dz": None,
            "sign_seeds_positive": int(sum(seed_signs)),
            "n_seeds": len(seed_signs),
            "p_raw": None,
            "p_adj_holm_localfamily3": None,
            "reject_localfamily3": None,
            "acc_threshold": None,
            "pass_non_inferiority": None,
            "pass_superiority": bool(cov_pass),
            "hybrid_coverage_mean": hyb_cov_mean,
            "control_coverage_mean": ctrl_cov_mean,
            "per_seed_delta_cov": ";".join(f"{d:.6f}" for d in per_seed_deltas),
        })

    out_df = pd.DataFrame(rows)

    if not out_df.empty:
        acc_mask = out_df["family"] == "F8_acc_primary"
        acc_p_raws = out_df.loc[acc_mask, "p_raw"].tolist()
        if acc_p_raws:
            placeholder_carryover = [1.0] * (args.cumulative_family_size - len(acc_p_raws))
            all_p = list(acc_p_raws) + placeholder_carryover
            adj_all = holm_pvalues(all_p)
            adj_for_hybrid = adj_all[: len(acc_p_raws)]
            out_df[f"p_adj_holm_prereg{args.cumulative_family_size}"] = float("nan")
            indices = out_df[acc_mask].index.tolist()
            for idx, p_adj_val in zip(indices, adj_for_hybrid, strict=True):
                out_df.at[idx, f"p_adj_holm_prereg{args.cumulative_family_size}"] = float(p_adj_val)
            out_df[f"reject_prereg{args.cumulative_family_size}"] = (
                out_df[f"p_adj_holm_prereg{args.cumulative_family_size}"] < args.alpha
            )

    out_path = RESULTS_DIR / out_csv
    out_df.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}: {out_df.shape}")
    if not out_df.empty:
        print("\n=== F8 accuracy (non-inferiority) ===")
        cols_acc = [
            "comparison_id", "K1_selected", "K2_selected", "strongest_pure",
            "n_paired", "mean_delta", "ci_lo", "ci_hi",
            "p_raw", "p_adj_holm_localfamily3", "reject_localfamily3",
            "sign_seeds_positive", "pass_non_inferiority", "pass_superiority",
        ]
        print(out_df[out_df["family"] == "F8_acc_primary"][cols_acc].to_string(index=False))
        print("\n=== F8 coverage (aggregate consistency) ===")
        cols_cov = [
            "comparison_id", "K1_selected", "K2_selected", "strongest_pure",
            "mean_delta", "hybrid_coverage_mean", "control_coverage_mean",
            "sign_seeds_positive", "pass_superiority",
        ]
        print(out_df[out_df["family"] == "F8_cov_aggregate"][cols_cov].to_string(index=False))


if __name__ == "__main__":
    main()
