"""Wilcoxon paired tests for the score-level ensemble."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
SAVED_DIR = REPO_ROOT / "saved" / "score_ensemble"
RESULTS_DIR = REPO_ROOT / "results"

SEEDS = (42, 43, 44)


def _load_per_user(seed: int, code_variant: str) -> pl.DataFrame | None:
    suffix = "" if code_variant == "real" else f"_{code_variant}"
    path = SAVED_DIR / f"seed{seed}{suffix}" / "per_user.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path).with_columns(
        pl.lit(seed).alias("seed"),
        pl.lit(code_variant).alias("code_variant"),
    )
    return df


def _gather_all() -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for seed in SEEDS:
        for cv in ("real", "permuted_uidstable"):
            df = _load_per_user(seed, cv)
            if df is not None:
                frames.append(df)
    return pl.concat(frames, how="diagonal")


def _best_lambda_per_group(summary: pl.DataFrame, code_variant: str, variant: str) -> float:
    sub = summary.filter(
        (pl.col("split") == "val")
        & (pl.col("T_gate") == 0)
        & (pl.col("code_variant") == code_variant)
        & (pl.col("variant") == variant)
    ).sort("ndcg@10_mean", descending=True)
    if sub.height == 0:
        raise ValueError(f"no val rows for {code_variant}/{variant}")
    return float(sub.head(1)["lambda"][0])


def _per_user_at(
    pu: pl.DataFrame, code_variant: str, variant: str, lam: float, split: str = "test"
) -> pl.DataFrame:
    return pu.filter(
        (pl.col("code_variant") == code_variant)
        & (pl.col("variant") == variant)
        & ((pl.col("lambda") - lam).abs() < 1e-9)
        & (pl.col("split") == split)
        & (pl.col("T_gate") == 0)
    )


def _paired(a: pl.DataFrame, b: pl.DataFrame, metric: str = "ndcg@10") -> tuple[np.ndarray, np.ndarray]:
    """Pair on uid only — per-uid means across seeds (paired-test fix, P4)."""
    a_mean = a.group_by("uid").agg(pl.col(metric).mean())
    b_mean = b.group_by("uid").agg(pl.col(metric).mean().alias(f"{metric}_b"))
    j = a_mean.join(b_mean, on="uid", how="inner")
    return j[metric].to_numpy(), j[f"{metric}_b"].to_numpy()


def _wilcoxon_one_sided_greater(diffs: np.ndarray) -> tuple[float, float]:
    nz = diffs[np.abs(diffs) > 1e-12]
    if nz.size == 0:
        return 0.0, 1.0
    res = wilcoxon(nz, alternative="greater")
    return float(res.statistic), float(res.pvalue)


def main() -> None:
    summary = pl.read_csv(RESULTS_DIR / "score_ensemble_summary.csv")
    pu = _gather_all()

    variants_to_test = ("hsk_prefix2_distinct", "hsk_prefix3_distinct", "hsk_adaptive_prefix")

    rows: list[dict] = []
    primary_idx: list[int] = []

    for var in variants_to_test:
        lam_real = _best_lambda_per_group(summary, "real", var)
        try:
            lam_perm = _best_lambda_per_group(summary, "permuted_uidstable", var)
        except ValueError:
            lam_perm = None

        a = _per_user_at(pu, "real", var, lam_real)
        b = _per_user_at(pu, "real", var, 0.0)
        for metric in ("ndcg@10", "recall@10"):
            xa, xb = _paired(a, b, metric)
            diffs = xa - xb
            stat, pval = _wilcoxon_one_sided_greater(diffs)
            rows.append({
                "comparison": f"real ensemble vs SASRec baseline",
                "variant": var,
                "lambda_a": lam_real, "lambda_b": 0.0,
                "metric": metric,
                "n_users": int(diffs.shape[0]),
                "mean_diff": float(diffs.mean()),
                "median_diff": float(np.median(diffs)),
                "statistic": stat,
                "p_value": pval,
                "primary": metric == "ndcg@10",
            })
            if metric == "ndcg@10":
                primary_idx.append(len(rows) - 1)

        if lam_perm is not None:
            a = _per_user_at(pu, "real", var, lam_real)
            b = _per_user_at(pu, "permuted_uidstable", var, lam_perm)
            for metric in ("ndcg@10", "recall@10"):
                xa, xb = _paired(a, b, metric)
                diffs = xa - xb
                stat, pval = _wilcoxon_one_sided_greater(diffs)
                rows.append({
                    "comparison": f"real ensemble vs permuted ensemble",
                    "variant": var,
                    "lambda_a": lam_real, "lambda_b": lam_perm,
                    "metric": metric,
                    "n_users": int(diffs.shape[0]),
                    "mean_diff": float(diffs.mean()),
                    "median_diff": float(np.median(diffs)),
                    "statistic": stat,
                    "p_value": pval,
                    "primary": metric == "ndcg@10",
                })
                if metric == "ndcg@10":
                    primary_idx.append(len(rows) - 1)

    n_primary = len(primary_idx)
    for i, row in enumerate(rows):
        if i in primary_idx:
            row["p_value_bonferroni"] = float(min(1.0, row["p_value"] * n_primary))
        else:
            row["p_value_bonferroni"] = float(row["p_value"])

    df = pl.DataFrame(rows)
    out = RESULTS_DIR / "stats_score_ensemble.csv"
    df.write_csv(out)
    print(f"wrote {out} ({df.height} rows; n_primary={n_primary})")
    with pl.Config(tbl_rows=30, fmt_str_lengths=50, tbl_cols=11):
        print(df)


if __name__ == "__main__":
    main()
