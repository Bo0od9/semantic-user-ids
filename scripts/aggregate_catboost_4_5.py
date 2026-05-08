"""Aggregate CatBoost results across all runs."""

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
    for d in sorted(SAVED_DIR.glob("catboost_4_5_*")):
        mj = d / "metrics.json"
        if not mj.exists():
            continue
        data = json.loads(mj.read_text(encoding="utf-8"))
        m = data["metrics"]
        ks = sorted({int(k) for metric in m.values() for k in metric.keys()})
        for K in ks:
            row = {
                "run": data["run_name"],
                "code_kind": data["code_kind"],
                "code_variant": data["code_variant"],
                "include_audio": bool(data.get("include_audio", False)),
                "seed": int(data["seed"]),
                "D_codes": int(data.get("D_codes", 0)),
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

    df = pl.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "catboost_4_5.csv"
    df.write_csv(out)
    print(f"Wrote {out} ({len(df)} rows)")
    print(df.sort(["K", "code_kind", "code_variant"]).to_pandas().to_string(index=False))

    group_keys = ["code_kind", "code_variant", "include_audio", "K"]
    metric_cols = [c for c in df.columns if c not in {*group_keys, "run", "seed", "D_codes", "best_iter"}]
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
    summary_out = RESULTS_DIR / "catboost_4_5_summary.csv"
    summary.write_csv(summary_out)
    print(f"Wrote {summary_out} ({len(summary)} rows)")


if __name__ == "__main__":
    main()
