"""Aggregate CatBoost results with interaction features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl

from src.data import RESULTS_DIR, SAVED_DIR  # noqa: E402


def main() -> None:
    rows: list[dict] = []
    for d in sorted(SAVED_DIR.glob("catboost_p5_*")):
        if "smoke" in d.name:
            continue
        mj = d / "metrics.json"
        if not mj.exists():
            continue
        data = json.loads(mj.read_text(encoding="utf-8"))
        m = data["metrics"]
        ks = sorted({int(k) for metric in m.values() for k in metric.keys()})
        for K in ks:
            row = {
                "run": data["run_name"],
                "feature_preset": data.get("feature_preset", ""),
                "features_variant": data.get("features_variant", ""),
                "loss_mode": data.get("loss_mode", "logloss"),
                "code_kind": data.get("code_kind", "none"),
                "code_variant": data.get("code_variant", "real"),
                "seed": int(data["seed"]),
                "n_features_total": int(data.get("n_features_total", -1)),
                "best_iter": int(data.get("best_iteration", -1)),
                "K": K,
            }
            for name, per_k in m.items():
                key = str(K)
                if key in per_k:
                    row[name] = float(per_k[key])
                elif K in per_k:
                    row[name] = float(per_k[K])
                else:
                    row[name] = float("nan")
            rows.append(row)

    if not rows:
        print("No P5 runs found.")
        return

    df = pl.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "catboost_p5.csv"
    df.write_csv(out)
    print(f"Wrote {out} ({len(df)} rows)")

    group_keys = [
        "feature_preset", "features_variant", "loss_mode",
        "code_kind", "code_variant", "K",
    ]
    excluded = {*group_keys, "run", "seed", "n_features_total", "best_iter"}
    metric_cols = [c for c in df.columns if c not in excluded]
    aggs = []
    for c in metric_cols:
        aggs.append(pl.col(c).mean().alias(f"{c}_mean"))
        aggs.append(pl.col(c).std(ddof=1).fill_null(0.0).alias(f"{c}_std"))
    aggs.append(pl.col("seed").len().alias("n_seeds"))
    summary = (
        df.group_by(group_keys)
        .agg(aggs)
        .sort(group_keys)
    )
    summary_out = RESULTS_DIR / "catboost_p5_summary.csv"
    summary.write_csv(summary_out)
    print(f"Wrote {summary_out} ({len(summary)} rows)")

    df10 = (
        df.filter(pl.col("K") == 10)
        .sort(["loss_mode", "feature_preset", "features_variant", "seed"])
        .select([
            "feature_preset", "features_variant", "loss_mode", "seed",
            "ndcg", "recall", "hitrate", "coverage", "best_iter",
        ])
    )
    print()
    print("=== K=10 summary ===")
    print(df10.to_pandas().to_string(index=False))

    base = (
        df10.filter(
            (pl.col("feature_preset") == "stats_only")
            & (pl.col("features_variant") == "real")
        )
        .select(["loss_mode", "seed", "ndcg", "recall", "hitrate"])
        .rename({"ndcg": "ndcg_base", "recall": "recall_base", "hitrate": "hitrate_base"})
    )
    if base.height > 0:
        joined = df10.join(base, on=["loss_mode", "seed"], how="left").with_columns([
            (pl.col("ndcg") - pl.col("ndcg_base")).alias("delta_ndcg_vs_stats"),
            (pl.col("recall") - pl.col("recall_base")).alias("delta_recall_vs_stats"),
            (pl.col("hitrate") - pl.col("hitrate_base")).alias("delta_hitrate_vs_stats"),
        ])
        print()
        print("=== Δ vs stats_only (same loss/seed) ===")
        cols = [
            "feature_preset", "features_variant", "loss_mode", "seed",
            "delta_ndcg_vs_stats", "delta_recall_vs_stats", "delta_hitrate_vs_stats",
        ]
        print(joined.select(cols).to_pandas().to_string(index=False))


if __name__ == "__main__":
    main()
