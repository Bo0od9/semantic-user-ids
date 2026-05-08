"""Aggregate the SASRec-Content last vs mean pooling comparison."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.data import RESULTS_DIR, USER_VECTORS_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


SEEDS = [42, 43, 44]
POOLINGS = ["last", "mean"]
METRICS = [("recall", 10), ("recall", 100), ("ndcg", 10), ("ndcg", 100), ("hitrate", 10), ("hitrate", 100)]
SPLITS = ["val", "test"]


def _vectors_dir(seed: int, pooling: str) -> Path:
    suffix = "" if pooling == "last" else "_mean"
    return USER_VECTORS_DIR / f"sasrec_content_seed{seed}{suffix}"


def load_metric_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pooling in POOLINGS:
        for seed in SEEDS:
            mfile = _vectors_dir(seed, pooling) / "metrics.json"
            with open(mfile, encoding="utf-8") as f:
                m = json.load(f)
            for split in SPLITS:
                for name, k in METRICS:
                    rows.append(
                        {
                            "pooling": pooling,
                            "seed": seed,
                            "split": split,
                            "metric": name,
                            "k": k,
                            "value": float(m[split][name][str(k)]),
                        }
                    )
    return rows


def aggregate_metrics(rows: list[dict[str, object]]) -> pl.DataFrame:
    df = pl.DataFrame(rows)
    return (
        df.group_by(["pooling", "split", "metric", "k"])
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").std(ddof=1).alias("std"),
            pl.len().alias("n_seeds"),
        )
        .sort(["split", "metric", "k", "pooling"])
    )


def aggregate_silhouette(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path)
    df = df.with_columns(
        pl.col("vectors_dir")
        .str.extract(r"seed(\d+)", 1)
        .cast(pl.Int64)
        .alias("seed"),
    )
    return (
        df.group_by(["pooling", "k"])
        .agg(
            pl.col("silhouette_audio").mean().alias("sil_audio_mean"),
            pl.col("silhouette_audio").std(ddof=1).alias("sil_audio_std"),
            pl.col("silhouette_audio_random_labels").mean().alias("sil_random_mean"),
            pl.len().alias("n_seeds"),
        )
        .sort(["k", "pooling"])
    )


def emit_unified_csv(metric_agg: pl.DataFrame, sil_agg: pl.DataFrame, out_path: Path) -> None:
    """Long-form CSV: one row per (criterion, sub-metric, pooling)."""
    metric_rows = [
        {
            "criterion": "recommendation",
            "sub_metric": f"{r['split']}/{r['metric']}@{r['k']}",
            "pooling": r["pooling"],
            "value_mean": float(r["mean"]),
            "value_std": 0.0 if r["std"] is None else float(r["std"]),
            "n_seeds": int(r["n_seeds"]),
        }
        for r in metric_agg.iter_rows(named=True)
    ]
    sil_rows = [
        {
            "criterion": "audio_homogeneity",
            "sub_metric": f"silhouette_audio_k{r['k']}",
            "pooling": r["pooling"],
            "value_mean": float(r["sil_audio_mean"]),
            "value_std": 0.0 if r["sil_audio_std"] is None else float(r["sil_audio_std"]),
            "n_seeds": int(r["n_seeds"]),
        }
        for r in sil_agg.iter_rows(named=True)
    ]
    pl.DataFrame(metric_rows + sil_rows).write_csv(out_path)


def _wins(metric_agg: pl.DataFrame, split: str = "test") -> dict[str, str]:
    """Per-sub-metric winner on test split (recommendation criterion)."""
    out: dict[str, str] = {}
    for name, k in METRICS:
        sub = metric_agg.filter(
            (pl.col("split") == split) & (pl.col("metric") == name) & (pl.col("k") == k)
        )
        last_val = sub.filter(pl.col("pooling") == "last")["mean"][0]
        mean_val = sub.filter(pl.col("pooling") == "mean")["mean"][0]
        out[f"{split}/{name}@{k}"] = (
            "mean" if mean_val > last_val else ("last" if last_val > mean_val else "tie")
        )
    return out


def _silhouette_wins(sil_agg: pl.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for k in sorted(sil_agg["k"].unique().to_list()):
        sub = sil_agg.filter(pl.col("k") == k)
        last_val = sub.filter(pl.col("pooling") == "last")["sil_audio_mean"][0]
        mean_val = sub.filter(pl.col("pooling") == "mean")["sil_audio_mean"][0]
        out[f"silhouette_audio_k{k}"] = (
            "mean" if mean_val > last_val else ("last" if last_val > mean_val else "tie")
        )
    return out


def main() -> None:
    metric_rows = load_metric_rows()
    metric_agg = aggregate_metrics(metric_rows)
    sil_path = RESULTS_DIR / "cluster_homogeneity.csv"
    sil_agg = aggregate_silhouette(sil_path)

    out_path = RESULTS_DIR / "sasrec_content_extraction.csv"
    emit_unified_csv(metric_agg, sil_agg, out_path)
    logger.info(f"unified table → {out_path}")

    rec_wins = _wins(metric_agg, split="test")
    sil_wins = _silhouette_wins(sil_agg)

    print("\n=== Recommendation metrics (test, mean ± std over 3 seeds) ===")
    for name, k in METRICS:
        sub = metric_agg.filter(
            (pl.col("split") == "test") & (pl.col("metric") == name) & (pl.col("k") == k)
        )
        last_row = sub.filter(pl.col("pooling") == "last").row(0, named=True)
        mean_row = sub.filter(pl.col("pooling") == "mean").row(0, named=True)
        delta_pct = 100.0 * (mean_row["mean"] - last_row["mean"]) / last_row["mean"]
        winner = rec_wins[f"test/{name}@{k}"]
        print(
            f"  test/{name}@{k:<3}  last = {last_row['mean']:.5f} ± {last_row['std']:.5f}   "
            f"mean = {mean_row['mean']:.5f} ± {mean_row['std']:.5f}   "
            f"Δ = {delta_pct:+.2f} %   winner = {winner}"
        )

    print("\n=== Audio cluster homogeneity (silhouette, mean ± std over 3 seeds) ===")
    print(
        f"  random-label baseline (k=4/8/16): "
        f"{sil_agg['sil_random_mean'][0]:.4f} / "
        f"{sil_agg['sil_random_mean'][2]:.4f} / "
        f"{sil_agg['sil_random_mean'][4]:.4f}"
    )
    for k in sorted(sil_agg["k"].unique().to_list()):
        sub = sil_agg.filter(pl.col("k") == k)
        last_row = sub.filter(pl.col("pooling") == "last").row(0, named=True)
        mean_row = sub.filter(pl.col("pooling") == "mean").row(0, named=True)
        delta_pct = (
            float("inf") if last_row["sil_audio_mean"] == 0
            else 100.0 * (mean_row["sil_audio_mean"] - last_row["sil_audio_mean"]) / abs(last_row["sil_audio_mean"])
        )
        winner = sil_wins[f"silhouette_audio_k{k}"]
        print(
            f"  k={k:<2}  last = {last_row['sil_audio_mean']:.4f} ± {last_row['sil_audio_std']:.4f}   "
            f"mean = {mean_row['sil_audio_mean']:.4f} ± {mean_row['sil_audio_std']:.4f}   "
            f"Δ = {delta_pct:+.1f} %   winner = {winner}"
        )

    n_rec_wins_mean = sum(1 for v in rec_wins.values() if v == "mean")
    n_rec_wins_last = sum(1 for v in rec_wins.values() if v == "last")
    n_sil_wins_mean = sum(1 for v in sil_wins.values() if v == "mean")
    n_sil_wins_last = sum(1 for v in sil_wins.values() if v == "last")

    print("\n=== Verdict (plan §1.4 decision tree) ===")
    print(
        f"  recommendation metrics on test: mean wins {n_rec_wins_mean}/{len(rec_wins)}, "
        f"last wins {n_rec_wins_last}/{len(rec_wins)}"
    )
    print(
        f"  silhouette audio:               mean wins {n_sil_wins_mean}/{len(sil_wins)}, "
        f"last wins {n_sil_wins_last}/{len(sil_wins)}"
    )
    if n_rec_wins_mean >= n_rec_wins_last and n_sil_wins_mean >= n_sil_wins_last:
        verdict = "USE mean (plan §1.4 case 1: mean ≥ last on both criteria)"
    elif n_rec_wins_last > n_rec_wins_mean and n_sil_wins_mean > n_sil_wins_last:
        verdict = "USE mean (plan §1.4 case 2: trade-off, interpretability priority)"
    elif n_rec_wins_mean == n_rec_wins_last and n_sil_wins_mean == n_sil_wins_last:
        verdict = "USE last (plan §1.4 case 3: comparable, prefer standard)"
    else:
        verdict = f"AMBIGUOUS — review numbers manually"
    print(f"  >>> {verdict}")


if __name__ == "__main__":
    main()
