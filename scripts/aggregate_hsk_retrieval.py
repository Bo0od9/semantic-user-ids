"""Multi-seed aggregation of HSK-Means neighbour-popularity retrieval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.paths import RESULTS_DIR  # noqa: E402

SAVED_ROOT = REPO_ROOT / "research" / "hskmeans" / "saved"

NUM_COLS = [
    "recall@10", "recall@100",
    "ndcg@10", "ndcg@100",
    "hitrate@10", "hitrate@100",
    "coverage@10", "coverage@100",
    "empty_group_fraction", "mean_group_size",
]


def _load_one(seed: int, code_variant: str) -> pd.DataFrame | None:
    suffix = "" if code_variant == "real" else f"_{code_variant}"
    path = SAVED_ROOT / f"neighbor_popularity_seed{seed}{suffix}" / "summary.csv"
    if not path.exists():
        print(f"[warn] missing {path}")
        return None
    df = pd.read_csv(path)
    df["seed"] = seed
    df["code_variant"] = code_variant
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--variants", nargs="+", default=["real", "permuted_uidstable"])
    ap.add_argument("--output", type=Path, default=RESULTS_DIR / "hsk_prefix_retrieval.csv")
    args = ap.parse_args()

    frames = []
    for seed in args.seeds:
        for cv in args.variants:
            df = _load_one(seed, cv)
            if df is not None:
                frames.append(df)
    if not frames:
        print("nothing to aggregate")
        return

    full = pd.concat(frames, ignore_index=True)

    grouped = (
        full.groupby(["variant", "split", "code_variant"])[NUM_COLS]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    grouped.columns = [
        c if isinstance(c, str) else (
            "_".join(s for s in c if s) if c[1] else c[0]
        )
        for c in grouped.columns
    ]
    out = args.output
    if not out.is_absolute():
        out = RESULTS_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(out, index=False)
    print(f"wrote {out}")

    pretty_cols = [
        "variant", "code_variant",
        "ndcg@10_mean", "ndcg@10_std",
        "recall@10_mean", "recall@10_std",
        "coverage@100_mean",
    ]
    keep = grouped["split"] == "test"
    test = grouped[keep][["variant", "code_variant"] + [
        f"{m}_{stat}" for m in ("ndcg@10", "recall@10", "coverage@100") for stat in ("mean", "std")
        if f"{m}_{stat}" in grouped.columns
    ]].copy()
    print("\nTEST split (3-seed mean ± std):")
    interesting = ["mostpop_distinct", "mostpop_listens", "prefix1_distinct", "prefix2_distinct", "prefix3_distinct", "knn50_distinct"]
    test = test[test["variant"].isin(interesting)]
    print(test.to_string(index=False))


if __name__ == "__main__":
    main()
