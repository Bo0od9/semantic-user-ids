"""Multi-seed aggregation of short-prefix retrieval (true cold-start)."""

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

SAVED_ROOT = SAVED_DIR / "short_prefix_retrieval"

NUM_COLS = [
    "recall@10",
    "ndcg@10",
    "hitrate@10",
    "coverage@10",
    "mean_group_size",
]


def _load_summary(seed: int, code_variant: str) -> pd.DataFrame | None:
    suffix = "" if code_variant == "real" else f"_{code_variant}"
    path = SAVED_ROOT / f"seed{seed}{suffix}" / "summary.csv"
    if not path.exists():
        print(f"[warn] missing {path}")
        return None
    return pd.read_csv(path)


def _aggregate(seeds: list[int], variants: list[str], output: Path) -> None:
    frames = []
    for s in seeds:
        for cv in variants:
            df = _load_summary(s, cv)
            if df is not None:
                frames.append(df)
    if not frames:
        print("nothing to aggregate")
        return
    full = pd.concat(frames, ignore_index=True)
    keep_cols = [c for c in NUM_COLS if c in full.columns]
    grouped = (
        full.groupby(["n", "method", "split", "code_variant"])[keep_cols]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    grouped.columns = [
        c if isinstance(c, str) else (
            "_".join(s for s in c if s) if c[1] else c[0]
        )
        for c in grouped.columns
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(output, index=False)
    print(f"wrote {output}")
    pretty = grouped[grouped["split"] == "test"].copy()
    pretty["key"] = pretty["method"] + "/" + pretty["code_variant"]
    cols = ["n", "key", "ndcg@10_mean", "ndcg@10_std", "recall@10_mean", "hitrate@10_mean"]
    cols = [c for c in cols if c in pretty.columns]
    print("\nTEST split summary:")
    print(pretty[cols].sort_values(["n", "key"]).to_string(index=False))


def _load_per_user(
    seed: int,
    code_variant: str,
    method: str,
    n: int,
    split: str,
) -> pd.DataFrame | None:
    suffix = "" if code_variant == "real" else f"_{code_variant}"
    path = SAVED_ROOT / f"seed{seed}{suffix}" / "per_user.parquet"
    if not path.exists():
        return None
    df = (
        pl.read_parquet(path)
        .filter(
            (pl.col("split") == split)
            & (pl.col("method") == method)
            & (pl.col("n") == n)
        )
        .to_pandas()
    )
    if df.empty:
        return None
    df = df.set_index("uid")[["recall@10", "ndcg@10"]]
    return df


def _collect_pooled(
    code_variant: str, method: str, n: int, seeds: list[int], split: str
) -> pd.DataFrame:
    """Per-uid metrics averaged across seeds (paired-test fix, P4)."""
    from scripts.utils.per_user_aggregate import aggregate_per_user_means

    frames = []
    for s in seeds:
        df = _load_per_user(s, code_variant, method, n, split)
        if df is None:
            continue
        df.index = pd.MultiIndex.from_arrays([[s] * len(df), df.index], names=["seed", "uid"])
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return aggregate_per_user_means(pd.concat(frames), cols=("recall@10", "ndcg@10"))


def _paired_wilcoxon(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, dict[str, float]]:
    common = a.index.intersection(b.index)
    out: dict[str, dict[str, float]] = {}
    for metric in a.columns:
        diff = a.loc[common, metric] - b.loc[common, metric]
        non_zero = diff[diff != 0]
        if len(non_zero) == 0:
            out[metric] = {
                "n_users": int(len(common)),
                "n_nonzero": 0,
                "mean_delta": float(diff.mean()),
                "W": float("nan"),
                "p_value": float("nan"),
            }
            continue
        w, p = wilcoxon(a.loc[common, metric], b.loc[common, metric], alternative="greater")
        out[metric] = {
            "n_users": int(len(common)),
            "n_nonzero": int(len(non_zero)),
            "mean_delta": float(diff.mean()),
            "W": float(w),
            "p_value": float(p),
        }
    return out


COMPARISONS = [
    ("hsk_prefix3 real > mostpop", "hsk_prefix3_distinct", "real",
     "mostpop_distinct", "real"),
    ("hsk_prefix3 real > hsk_prefix3 permuted_uidstable", "hsk_prefix3_distinct", "real",
     "hsk_prefix3_distinct", "permuted_uidstable"),
    ("hsk_prefix2 real > mostpop", "hsk_prefix2_distinct", "real",
     "mostpop_distinct", "real"),
    ("hsk_prefix2 real > hsk_prefix2 permuted_uidstable", "hsk_prefix2_distinct", "real",
     "hsk_prefix2_distinct", "permuted_uidstable"),
    ("sasrec_id_short > mostpop", "sasrec_id_short", "real",
     "mostpop_distinct", "real"),
    ("hsk_prefix3 real > sasrec_id_short", "hsk_prefix3_distinct", "real",
     "sasrec_id_short", "real"),
    ("content_knn > mostpop", "content_knn_distinct", "real",
     "mostpop_distinct", "real"),
]


def _stats(seeds: list[int], n_list: list[int], split: str, output: Path) -> None:
    rows = []
    for n in n_list:
        for desc, a_m, a_cv, b_m, b_cv in COMPARISONS:
            a = _collect_pooled(a_cv, a_m, n, seeds, split)
            b = _collect_pooled(b_cv, b_m, n, seeds, split)
            if a.empty or b.empty:
                continue
            stats = _paired_wilcoxon(a[["recall@10", "ndcg@10"]], b[["recall@10", "ndcg@10"]])
            for metric, s in stats.items():
                rows.append({
                    "n": n,
                    "comparison": desc,
                    "metric": metric,
                    "split": split,
                    **s,
                })
    if not rows:
        print("nothing computed for stats")
        return
    df = pd.DataFrame(rows)
    n_tests = len(df)
    df["p_bonferroni"] = (df["p_value"] * n_tests).clip(upper=1.0)
    df["reject_at_0.05"] = df["p_bonferroni"] < 0.05
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"wrote {output}")
    cols = ["n", "comparison", "metric", "n_users", "mean_delta", "p_value", "p_bonferroni", "reject_at_0.05"]
    print(df[cols].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--variants", nargs="+", default=["real", "permuted_uidstable"])
    ap.add_argument("--n-list", type=int, nargs="+", default=[1, 5, 10, 25, 50])
    ap.add_argument("--summary-output", type=Path, default=RESULTS_DIR / "short_prefix_retrieval.csv")
    ap.add_argument("--stats-output", type=Path, default=RESULTS_DIR / "short_prefix_stats.csv")
    ap.add_argument("--stats-split", choices=["val", "test"], default="test")
    args = ap.parse_args()

    _aggregate(args.seeds, args.variants, args.summary_output)
    _stats(args.seeds, args.n_list, args.stats_split, args.stats_output)


if __name__ == "__main__":
    main()
