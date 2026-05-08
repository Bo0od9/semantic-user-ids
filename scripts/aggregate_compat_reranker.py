"""Aggregate compatibility-reranker runs into one CSV."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from src.data import RESULTS_DIR, SAVED_DIR  # noqa: E402


_SUBSTRATE_RE = re.compile(r"__substrate_(?P<tag>[A-Za-z0-9_]+?)_seed\d+$")


def _parse_substrate(run_name: str) -> str:
    m = _SUBSTRATE_RE.search(run_name)
    return m.group("tag") if m else "content"


def main() -> int:
    rows: list[dict] = []
    for d in sorted(SAVED_DIR.glob("catboost_compat_*")):
        mj = d / "metrics.json"
        if not mj.exists():
            continue
        data = json.loads(mj.read_text(encoding="utf-8"))
        m = data.get("metrics", {})
        ks = sorted({int(k) for metric in m.values() for k in metric.keys()})
        for K in ks:
            run_name = data.get("run_name", d.name)
            row = {
                "run": run_name,
                "experiment": data.get("experiment", "sprint2_compat_reranker"),
                "feature_preset": data.get("feature_preset", ""),
                "variant": data.get("variant", ""),
                "compat_variant_tag": data.get("compat_variant_tag", "real"),
                "substrate": _parse_substrate(run_name),
                "seed": int(data["seed"]),
                "n_features_total": int(data.get("n_features_total", -1)),
                "best_iter": int(data.get("best_iteration", -1)),
                "n_eval_users": int(data.get("n_eval_users", -1)),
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
        print("No compat-reranker runs found.")
        return 0

    df = pl.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "semantic_compat_reranker.csv"
    df.write_csv(out)
    print(f"Wrote {out} ({len(df)} rows)")

    df10 = (
        df.filter(pl.col("K") == 10)
        .sort(["feature_preset", "variant", "seed"])
        .select(
            [
                "feature_preset",
                "variant",
                "seed",
                "ndcg",
                "recall",
                "hitrate",
                "coverage",
                "best_iter",
            ]
        )
    )
    print("\n=== K=10 summary ===")
    print(df10.to_pandas().to_string(index=False))

    base = (
        df10.filter(pl.col("variant") == "stats_only")
        .select(["seed", "ndcg", "recall", "hitrate"])
        .rename(
            {"ndcg": "ndcg_base", "recall": "recall_base", "hitrate": "hitrate_base"}
        )
    )
    if base.height > 0:
        joined = df10.join(base, on="seed", how="left").with_columns(
            [
                (pl.col("ndcg") - pl.col("ndcg_base")).alias("delta_ndcg_vs_stats"),
                (pl.col("recall") - pl.col("recall_base")).alias(
                    "delta_recall_vs_stats"
                ),
                (pl.col("hitrate") - pl.col("hitrate_base")).alias(
                    "delta_hitrate_vs_stats"
                ),
            ]
        )
        print("\n=== Δ vs stats_only (same seed) ===")
        print(
            joined.select(
                [
                    "feature_preset",
                    "variant",
                    "seed",
                    "ndcg",
                    "delta_ndcg_vs_stats",
                    "delta_recall_vs_stats",
                ]
            )
            .filter(pl.col("variant") != "stats_only")
            .to_pandas()
            .to_string(index=False)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
