"""Aggregate hybrid candidate-generation runs across seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402

NUM_COLS = [
    "candidate_recall@M",
    "candidate_hitrate@M",
    "candidate_coverage",
    "rerank_recall@10",
    "rerank_ndcg@10",
    "rerank_hitrate@10",
    "rerank_coverage@10",
    "ratio_ndcg10_to_full",
    "long_tail_recall@10",
    "novelty@10",
    "intra_list_diversity@10",
    "gini@10",
]

GROUP_KEYS = [
    "split", "generator", "pair_name", "source_a", "source_b",
    "K1", "K2", "M", "effective_seen_policy",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--seen-policy", choices=["keep_seen", "exclude_seen"], required=True)
    ap.add_argument("--out-csv", default=None,
                    help="Default = hybrid_candidate_generation_{policy}.csv")
    ap.add_argument("--full-grid-out-csv", default=None,
                    help="Default = hybrid_candidate_generation_{policy}_full_grid.csv")
    ap.add_argument("--primary-M", type=int, default=1000,
                    help="M for val-best selection (default 1000).")
    args = ap.parse_args()

    out_csv = args.out_csv or f"hybrid_candidate_generation_{args.seen_policy}.csv"
    full_csv = args.full_grid_out_csv or f"hybrid_candidate_generation_{args.seen_policy}_full_grid.csv"

    sub_root = SAVED_DIR / f"hybrid_candidate_generation_{args.seen_policy}"

    frames: list[pl.DataFrame] = []
    for seed in args.seeds:
        p = sub_root / f"seed{seed}" / "summary.csv"
        if not p.exists():
            print(f"[skip] missing {p}")
            continue
        frames.append(pl.read_csv(p))
    if not frames:
        print("ERROR: no per-seed summary.csv files found")
        sys.exit(1)
    full = pl.concat(frames, how="diagonal_relaxed")

    agg_exprs: list[pl.Expr] = []
    for c in NUM_COLS:
        if c in full.columns:
            agg_exprs.append(pl.col(c).mean().alias(f"{c}_mean"))
            agg_exprs.append(pl.col(c).std().alias(f"{c}_std"))
    agg_exprs.append(pl.len().alias("n_seeds"))

    agg = full.group_by(GROUP_KEYS).agg(agg_exprs).sort(GROUP_KEYS)

    full_grid_path = RESULTS_DIR / full_csv
    agg.write_csv(full_grid_path)
    print(f"wrote {full_grid_path}: {agg.shape}")

    primary_M = args.primary_M
    hybrid_only = agg.filter(
        (pl.col("M") == primary_M)
        & (pl.col("pair_name").str.starts_with("pure_").not_())
    )
    val_rows = hybrid_only.filter(pl.col("split") == "val").select(
        [
            "pair_name", "source_a", "source_b", "K1", "K2",
            "rerank_ndcg@10_mean",
        ]
    )
    val_best = (
        val_rows
        .sort(["pair_name", pl.col("rerank_ndcg@10_mean").rank("ordinal", descending=True), "K2"])
        .group_by(["pair_name", "source_a", "source_b"])
        .agg([
            pl.col("rerank_ndcg@10_mean").first().alias("val_best_ndcg10"),
            pl.col("K1").first().alias("K1_selected_on_val"),
            pl.col("K2").first().alias("K2_selected_on_val"),
        ])
    )
    print("\n--- val-best (K1*, K2*) per pair @ M=%d ---" % primary_M)
    print(val_best)

    pure_rows = agg.filter(pl.col("pair_name").str.starts_with("pure_"))
    hybrid_primary = (
        hybrid_only
        .join(val_best, on=["pair_name", "source_a", "source_b"], how="inner")
        .filter(
            (pl.col("K1") == pl.col("K1_selected_on_val"))
            & (pl.col("K2") == pl.col("K2_selected_on_val"))
        )
    )

    pure_with_sel = pure_rows.with_columns([
        pl.lit(None).cast(pl.Int64).alias("K1_selected_on_val"),
        pl.lit(None).cast(pl.Int64).alias("K2_selected_on_val"),
        pl.lit(None).cast(pl.Float64).alias("val_best_ndcg10"),
    ])

    primary = pl.concat([hybrid_primary, pure_with_sel], how="diagonal_relaxed").sort(
        ["split", "pair_name", "M"]
    )
    primary_path = RESULTS_DIR / out_csv
    primary.write_csv(primary_path)
    print(f"\nwrote {primary_path}: {primary.shape}")

    print("\n=== TEST primary endpoints ===")
    print(
        primary
        .filter(pl.col("split") == "test")
        .select([
            "pair_name", "K1_selected_on_val", "K2_selected_on_val", "M",
            "rerank_ndcg@10_mean", "rerank_coverage@10_mean",
        ])
        .sort(["M", "pair_name"])
    )


if __name__ == "__main__":
    main()
