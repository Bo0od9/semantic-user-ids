"""Aggregate score-level ensemble results (see ``run_score_ensemble.py``)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
SAVED_DIR = REPO_ROOT / "saved" / "score_ensemble"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEEDS = (42, 43, 44)
CODE_VARIANTS = ("real", "permuted_uidstable", "random_hash_user")


def _load_one(seed: int, code_variant: str) -> pl.DataFrame | None:
    suffix = "" if code_variant == "real" else f"_{code_variant}"
    path = SAVED_DIR / f"seed{seed}{suffix}" / "summary.csv"
    if not path.exists():
        return None
    df = pl.read_csv(path)
    if "code_variant" not in df.columns:
        df = df.with_columns(pl.lit(code_variant).alias("code_variant"))
    return df


def main() -> None:
    frames: list[pl.DataFrame] = []
    for seed in SEEDS:
        for cv in CODE_VARIANTS:
            df = _load_one(seed, cv)
            if df is None:
                print(f"missing: seed={seed} cv={cv}")
                continue
            frames.append(df)
    if not frames:
        raise RuntimeError("no summaries found")
    full = pl.concat(frames, how="diagonal")
    full.write_csv(RESULTS_DIR / "score_ensemble.csv")
    print(f"wrote {RESULTS_DIR / 'score_ensemble.csv'} ({full.height} rows)")

    group_cols = ["code_variant", "variant", "T_gate", "lambda", "split"]
    metric_cols = ["recall@10", "ndcg@10", "hitrate@10", "coverage@10"]
    agg_exprs: list[pl.Expr] = []
    for m in metric_cols:
        agg_exprs.append(pl.col(m).mean().alias(f"{m}_mean"))
        agg_exprs.append(pl.col(m).std().alias(f"{m}_std"))
        agg_exprs.append(pl.col(m).count().alias(f"{m}_n"))
    summary = full.group_by(group_cols).agg(agg_exprs).sort(group_cols)
    summary.write_csv(RESULTS_DIR / "score_ensemble_summary.csv")
    print(f"wrote {RESULTS_DIR / 'score_ensemble_summary.csv'} ({summary.height} rows)")

    val = summary.filter(pl.col("split") == "val")
    test = summary.filter(pl.col("split") == "test")
    best_per_group = (
        val.sort("ndcg@10_mean", descending=True)
        .group_by(["code_variant", "variant", "T_gate"], maintain_order=True)
        .head(1)
        .select(["code_variant", "variant", "T_gate", "lambda", "ndcg@10_mean"])
        .rename({"lambda": "best_lambda", "ndcg@10_mean": "val_ndcg10_mean_at_best"})
    )
    best_test = test.join(
        best_per_group, on=["code_variant", "variant", "T_gate"]
    ).filter(pl.col("lambda") == pl.col("best_lambda"))
    best_test = best_test.select(
        ["code_variant", "variant", "T_gate", "best_lambda",
         "val_ndcg10_mean_at_best",
         "ndcg@10_mean", "ndcg@10_std",
         "recall@10_mean", "recall@10_std",
         "hitrate@10_mean", "hitrate@10_std",
         "coverage@10_mean", "coverage@10_std"]
    ).rename({
        "ndcg@10_mean": "test_ndcg10_mean", "ndcg@10_std": "test_ndcg10_std",
        "recall@10_mean": "test_recall10_mean", "recall@10_std": "test_recall10_std",
        "hitrate@10_mean": "test_hitrate10_mean", "hitrate@10_std": "test_hitrate10_std",
        "coverage@10_mean": "test_coverage10_mean", "coverage@10_std": "test_coverage10_std",
    }).sort(["variant", "T_gate", "code_variant"])
    best_test.write_csv(RESULTS_DIR / "score_ensemble_best.csv")
    print(f"wrote {RESULTS_DIR / 'score_ensemble_best.csv'} ({best_test.height} rows)")
    print(best_test)


if __name__ == "__main__":
    main()
