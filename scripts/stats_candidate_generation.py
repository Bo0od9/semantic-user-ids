"""Paired Wilcoxon for P1 candidate generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402

ROOT = SAVED_DIR / "candidate_generation"


def _load_per_user(
    seed: int,
    code_variant: str,
    generator: str,
    M: int,
    split: str,
    file: str,
    metric_cols: list[str],
) -> pd.DataFrame | None:
    suffix = "" if code_variant == "real" else f"_{code_variant}"
    path = ROOT / f"seed{seed}{suffix}" / file
    if not path.exists():
        return None
    df = pl.read_parquet(path).filter(
        (pl.col("split") == split)
        & (pl.col("generator") == generator)
        & (pl.col("M") == M)
    ).to_pandas()
    if df.empty:
        return None
    df = df.set_index("uid")[metric_cols]
    return df


def _collect(
    seeds: list[int],
    code_variant: str,
    generator: str,
    M: int,
    split: str,
    file: str,
    metric_cols: list[str],
) -> pd.DataFrame:
    """Per-uid metrics averaged across seeds (paired-test fix, P4)."""
    from scripts.utils.per_user_aggregate import aggregate_per_user_means

    frames = []
    for s in seeds:
        df = _load_per_user(s, code_variant, generator, M, split, file, metric_cols)
        if df is None:
            continue
        df.index = pd.MultiIndex.from_arrays(
            [[s] * len(df), df.index], names=["seed", "uid"]
        )
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return aggregate_per_user_means(pd.concat(frames), cols=tuple(metric_cols))


def _paired(
    a: pd.DataFrame, b: pd.DataFrame, metric: str, alt: str = "greater"
) -> dict[str, float]:
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return {"n_users": 0, "mean_delta": float("nan"),
                "p_value": float("nan"), "W": float("nan")}
    diff = a.loc[common, metric] - b.loc[common, metric]
    non_zero = diff[diff != 0]
    if len(non_zero) == 0:
        return {
            "n_users": int(len(common)),
            "mean_delta": float(diff.mean()),
            "p_value": 1.0,
            "W": float("nan"),
        }
    w, p = wilcoxon(a.loc[common, metric], b.loc[common, metric], alternative=alt)
    return {
        "n_users": int(len(common)),
        "mean_delta": float(diff.mean()),
        "p_value": float(p),
        "W": float(w),
    }


RERANK_PAIRS = [
    ("#C1", "hsk_prefix3_distinct", "real", "global_pop",            "real",
     "per_user.parquet", "ndcg@10"),
    ("#C2", "hsk_prefix3_distinct", "real", "hsk_prefix3_distinct",  "permuted_uidstable",
     "per_user.parquet", "ndcg@10"),
    ("#C3", "hsk_prefix2_distinct", "real", "global_pop",            "real",
     "per_user.parquet", "ndcg@10"),
    ("#C4", "hsk_prefix2_distinct", "real", "hsk_prefix2_distinct",  "permuted_uidstable",
     "per_user.parquet", "ndcg@10"),
    ("#C5", "union_semantic",       "real", "global_pop",            "real",
     "per_user.parquet", "ndcg@10"),
    ("#C6", "union_semantic",       "real", "union_semantic",        "permuted_uidstable",
     "per_user.parquet", "ndcg@10"),
]
CAND_PAIRS = [
    ("#D1", "hsk_prefix3_distinct", "real", "global_pop",            "real",
     "candidate_per_user.parquet", "candidate_recall"),
    ("#D2", "hsk_prefix3_distinct", "real", "hsk_prefix3_distinct",  "permuted_uidstable",
     "candidate_per_user.parquet", "candidate_recall"),
    ("#D3", "union_semantic",       "real", "global_pop",            "real",
     "candidate_per_user.parquet", "candidate_recall"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--Ms", type=int, nargs="+",
                    default=[100, 500, 1000, 5000])
    args = ap.parse_args()

    rows: list[dict[str, object]] = []
    pair_specs = [("rerank", *p) for p in RERANK_PAIRS] + \
                 [("candidate", *p) for p in CAND_PAIRS]

    for kind, pid, a_gen, a_cv, b_gen, b_cv, file, metric in pair_specs:
        for M in args.Ms:
            a = _collect(args.seeds, a_cv, a_gen, M, args.split, file, [metric])
            b = _collect(args.seeds, b_cv, b_gen, M, args.split, file, [metric])
            if a.empty or b.empty:
                print(f"[skip] {pid} M={M}: missing")
                continue
            stats = _paired(a, b, metric)
            rows.append({
                "pair": pid,
                "kind": kind,
                "A": f"{a_gen}/{a_cv}",
                "B": f"{b_gen}/{b_cv}",
                "M": int(M),
                "metric": metric,
                "split": args.split,
                **stats,
            })

    if not rows:
        print("nothing computed")
        return

    df = pd.DataFrame(rows)
    n_tests = len(df)
    df["p_bonferroni"] = (df["p_value"] * n_tests).clip(upper=1.0)
    df["reject_at_0.05"] = df["p_bonferroni"] < 0.05

    out = RESULTS_DIR / "candidate_generation_stats.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}; {n_tests} tests")
    cols = ["pair", "kind", "M", "metric", "n_users", "mean_delta",
            "p_value", "p_bonferroni", "reject_at_0.05"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
