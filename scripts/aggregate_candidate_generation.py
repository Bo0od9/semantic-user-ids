"""Aggregate P1 candidate generation runs (multi-seed × code-variant)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402

ROOT = SAVED_DIR / "candidate_generation"

NUM_COLS = [
    "candidate_recall@M",
    "candidate_hitrate@M",
    "candidate_coverage",
    "rerank_recall@10",
    "rerank_ndcg@10",
    "rerank_hitrate@10",
    "rerank_coverage@10",
    "ratio_ndcg10_to_full",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--variants", type=str, nargs="+",
                    default=["real", "permuted_uidstable"])
    args = ap.parse_args()

    rows: list[pl.DataFrame] = []
    for seed in args.seeds:
        for variant in args.variants:
            suffix = "" if variant == "real" else f"_{variant}"
            path = ROOT / f"seed{seed}{suffix}" / "summary.csv"
            if not path.exists():
                print(f"[skip] missing {path}")
                continue
            df = pl.read_csv(path)
            rows.append(df)

    if not rows:
        print("no data found")
        return

    full = pl.concat(rows, how="diagonal_relaxed")
    full_path = RESULTS_DIR / "candidate_generation_full.csv"
    full.write_csv(full_path)
    print(f"wrote {full_path}: {full.shape}")

    group_cols = ["code_variant", "split", "generator", "M"]
    agg_exprs = []
    for c in NUM_COLS:
        if c in full.columns:
            agg_exprs.append(pl.col(c).mean().alias(f"{c}_mean"))
            agg_exprs.append(pl.col(c).std().alias(f"{c}_std"))
    agg_exprs.append(pl.len().alias("n_seeds"))

    agg = full.group_by(group_cols).agg(agg_exprs).sort(group_cols)
    out_path = RESULTS_DIR / "candidate_generation.csv"
    agg.write_csv(out_path)
    print(f"wrote {out_path}: {agg.shape}")
    print(agg.head(20))


if __name__ == "__main__":
    main()
