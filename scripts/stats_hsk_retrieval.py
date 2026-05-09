"""Paired Wilcoxon for HSK-Means prefix retrieval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from src.data.paths import RESULTS_DIR  # noqa: E402

SAVED_ROOT = REPO_ROOT / "research" / "hskmeans" / "saved"


def _load_per_user(seed: int, code_variant: str, variant: str, split: str) -> pd.DataFrame | None:
    suffix = "" if code_variant == "real" else f"_{code_variant}"
    path = SAVED_ROOT / f"neighbor_popularity_seed{seed}{suffix}" / "per_user.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path).filter(
        (pl.col("split") == split) & (pl.col("variant") == variant)
    ).to_pandas()
    df = df.set_index("uid")[["recall@10", "ndcg@10"]]
    return df


def _collect_pooled(
    code_variant: str, variant: str, seeds: list[int], split: str
) -> pd.DataFrame:
    """Per-uid metrics averaged across seeds (paired-test fix, P4)."""
    from scripts.utils.per_user_aggregate import aggregate_per_user_means

    frames = []
    for s in seeds:
        df = _load_per_user(s, code_variant, variant, split)
        if df is None:
            print(f"[warn] missing per_user for seed={s} {code_variant} {variant}")
            continue
        df.index = pd.MultiIndex.from_arrays([[s] * len(df), df.index], names=["seed", "uid"])
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return aggregate_per_user_means(pd.concat(frames), cols=("recall@10", "ndcg@10"))


def _paired_wilcoxon(
    a: pd.DataFrame, b: pd.DataFrame, alternative: str = "greater"
) -> dict[str, dict[str, float]]:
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
        w, p = wilcoxon(
            a.loc[common, metric], b.loc[common, metric], alternative=alternative
        )
        out[metric] = {
            "n_users": int(len(common)),
            "n_nonzero": int(len(non_zero)),
            "mean_delta": float(diff.mean()),
            "W": float(w),
            "p_value": float(p),
        }
    return out


PAIRS = [
    ("#H1", "prefix3_distinct real     > prefix3_distinct permuted_uidstable",
     "prefix3_distinct", "real", "prefix3_distinct", "permuted_uidstable", "greater"),
    ("#H2", "prefix2_distinct real     > prefix2_distinct permuted_uidstable",
     "prefix2_distinct", "real", "prefix2_distinct", "permuted_uidstable", "greater"),
    ("#H3", "prefix1_distinct real     > prefix1_distinct permuted_uidstable",
     "prefix1_distinct", "real", "prefix1_distinct", "permuted_uidstable", "greater"),
    ("#H4", "prefix3_distinct real     > mostpop_distinct",
     "prefix3_distinct", "real", "mostpop_distinct", "real", "greater"),
    ("#H5", "prefix2_distinct real     > mostpop_distinct",
     "prefix2_distinct", "real", "mostpop_distinct", "real", "greater"),
    ("#H6", "prefix3_distinct real     > prefix2_distinct real",
     "prefix3_distinct", "real", "prefix2_distinct", "real", "greater"),
    ("#H7", "prefix3_distinct real     > prefix3_listens real",
     "prefix3_distinct", "real", "prefix3_listens", "real", "greater"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument(
        "--output", type=Path, default=RESULTS_DIR / "stats_hsk_prefix_retrieval.csv"
    )
    args = ap.parse_args()

    rows = []
    for pair_id, desc, a_var, a_cv, b_var, b_cv, alt in PAIRS:
        a = _collect_pooled(a_cv, a_var, args.seeds, args.split)
        b = _collect_pooled(b_cv, b_var, args.seeds, args.split)
        if a.empty or b.empty:
            print(f"[skip] {pair_id}: missing data")
            continue
        stats = _paired_wilcoxon(a[["recall@10", "ndcg@10"]], b[["recall@10", "ndcg@10"]], alt)
        for metric, s in stats.items():
            rows.append({
                "pair": pair_id,
                "description": desc,
                "alternative": alt,
                "metric": metric,
                "split": args.split,
                **s,
            })

    if not rows:
        print("nothing computed")
        return

    df = pd.DataFrame(rows)
    n_tests = len(df)
    df["p_bonferroni"] = (df["p_value"] * n_tests).clip(upper=1.0)
    df["reject_at_0.05"] = df["p_bonferroni"] < 0.05

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}")
    cols = [
        "pair", "description", "metric", "n_users", "mean_delta",
        "p_value", "p_bonferroni", "reject_at_0.05",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
