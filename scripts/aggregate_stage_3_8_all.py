"""Aggregate the representation-substitution results across seeds (mean ± std)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from src.data import RESULTS_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


METRICS = ["recall@10", "ndcg@10", "hitrate@10", "coverage@100"]


def _agg_mean_std(df: pl.DataFrame, group_cols: list[str], value_cols: list[str]) -> pl.DataFrame:
    exprs: list[pl.Expr] = []
    for c in value_cols:
        exprs.append(pl.col(c).mean().alias(f"{c}_mean"))
        exprs.append(pl.col(c).std(ddof=0).alias(f"{c}_std"))
    return df.group_by(group_cols).agg(exprs).sort(group_cols)


def _deltas(df: pl.DataFrame, split: str) -> pl.DataFrame:
    """Per-seed delta: z_q − baseline, z_q − permuted, z_q − pca_recon."""
    d = df.filter(pl.col("split") == split)
    base = (
        d.filter(pl.col("variant") == "baseline")
        .select([*METRICS])
        .rename({c: f"{c}__baseline" for c in METRICS})
    )
    zq = (
        d.filter(pl.col("variant") == "z_q")
        .select(["seed", "family", *METRICS])
        .rename({c: f"{c}__z_q" for c in METRICS})
    )
    zqp = (
        d.filter(pl.col("variant") == "z_q_permuted")
        .select(["seed", "family", *METRICS])
        .rename({c: f"{c}__z_q_permuted" for c in METRICS})
    )
    zpca = (
        d.filter(pl.col("variant") == "z_u_pca_recon")
        .select(["seed", "family", *METRICS])
        .rename({c: f"{c}__z_u_pca_recon" for c in METRICS})
    )
    merged = zq.join(zqp, on=["seed", "family"], how="inner")
    merged = merged.join(zpca, on=["seed", "family"], how="inner")
    merged = merged.join(base, how="cross")
    delta_exprs: list[pl.Expr] = []
    for m in METRICS:
        delta_exprs.append(
            (pl.col(f"{m}__z_q") - pl.col(f"{m}__baseline")).alias(f"delta_{m}_vs_baseline")
        )
        delta_exprs.append(
            (pl.col(f"{m}__z_q") - pl.col(f"{m}__z_q_permuted")).alias(
                f"delta_{m}_vs_permuted"
            )
        )
        delta_exprs.append(
            (pl.col(f"{m}__z_q") - pl.col(f"{m}__z_u_pca_recon")).alias(
                f"delta_{m}_vs_pca"
            )
        )
    deltas_per_seed = merged.select(["seed", "family", *delta_exprs])
    delta_value_cols = [c for c in deltas_per_seed.columns if c.startswith("delta_")]
    agg = _agg_mean_std(deltas_per_seed, ["family"], delta_value_cols)
    return agg.with_columns(pl.lit(split).alias("split"))


def main() -> None:
    in_path = RESULTS_DIR / "exp_3_8_all.csv"
    out_summary = RESULTS_DIR / "exp_3_8_all_summary.csv"
    out_deltas = RESULTS_DIR / "exp_3_8_all_deltas.csv"

    df = pl.read_csv(in_path)
    logger.info(f"loaded {in_path}  rows={len(df)}")

    value_cols = [*METRICS, "tokenizer_mse_test"]
    summary = _agg_mean_std(df, ["family", "variant", "split"], value_cols)
    summary = summary.sort(["split", "family", "variant"])
    summary.write_csv(out_summary)
    logger.info(f"wrote {out_summary}  rows={len(summary)}")

    delta_parts = [_deltas(df, split=s) for s in ("val", "test")]
    deltas = pl.concat(delta_parts, how="diagonal").sort(["split", "family"])
    deltas.write_csv(out_deltas)
    logger.info(f"wrote {out_deltas}  rows={len(deltas)}")

    print("\n=== test, mean ± std ===")
    test_view = summary.filter(pl.col("split") == "test").select(
        [
            "family",
            "variant",
            "recall@10_mean",
            "recall@10_std",
            "ndcg@10_mean",
            "ndcg@10_std",
            "hitrate@10_mean",
            "hitrate@10_std",
            "coverage@100_mean",
            "tokenizer_mse_test_mean",
        ]
    )
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=200):
        print(test_view)


if __name__ == "__main__":
    main()
