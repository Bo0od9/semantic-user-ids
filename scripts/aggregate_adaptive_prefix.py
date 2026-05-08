"""Aggregate the adaptive prefix sweep across seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.paths import RESULTS_DIR  # noqa: E402

SAVED_ROOT = REPO_ROOT / "research" / "hskmeans" / "saved"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--variants", nargs="+", default=["real", "permuted_uidstable"])
    ap.add_argument("--output", type=Path, default=RESULTS_DIR / "adaptive_prefix_summary.csv")
    args = ap.parse_args()

    rows = []
    for cv in args.variants:
        suffix = "" if cv == "real" else f"_{cv}"
        for seed in args.seeds:
            path = SAVED_ROOT / f"adaptive_prefix_seed{seed}{suffix}" / "sweep.csv"
            if not path.exists():
                print(f"[warn] missing {path}")
                continue
            df = pd.read_csv(path)
            val = df[df["split"] == "val"]
            test = df[df["split"] == "test"]
            best = val.loc[val["ndcg@10"].idxmax()]
            T_u, T_i = int(best["T_users"]), int(best["T_items"])
            test_match = test[(test["T_users"] == T_u) & (test["T_items"] == T_i)].iloc[0]
            rows.append({
                "seed": seed,
                "code_variant": cv,
                "best_T_users": T_u,
                "best_T_items": T_i,
                "val_ndcg@10": float(best["ndcg@10"]),
                "val_recall@10": float(best["recall@10"]),
                "test_ndcg@10": float(test_match["ndcg@10"]),
                "test_recall@10": float(test_match["recall@10"]),
                "test_coverage@100": float(test_match["coverage@100"]),
                "test_d3_n": int(test_match["depth3_n"]),
                "test_d2_n": int(test_match["depth2_n"]),
                "test_d1_n": int(test_match["depth1_n"]),
                "test_d0_n": int(test_match["depth0_n"]),
            })

    df = pd.DataFrame(rows)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}")
    print(df.to_string(index=False))

    print("\n3-seed summary (test):")
    grp = df.groupby("code_variant").agg(
        test_ndcg10_mean=("test_ndcg@10", "mean"),
        test_ndcg10_std=("test_ndcg@10", "std"),
        test_recall10_mean=("test_recall@10", "mean"),
        test_recall10_std=("test_recall@10", "std"),
        test_coverage100_mean=("test_coverage@100", "mean"),
        n_seeds=("seed", "count"),
    )
    print(grp.to_string())


if __name__ == "__main__":
    main()
