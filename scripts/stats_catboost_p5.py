"""Paired Wilcoxon (NDCG@10) for the CatBoost primary comparisons."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

from src.data import RESULTS_DIR, SAVED_DIR  # noqa: E402


def load(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(SAVED_DIR / name / "per_user_at10.npz")
    return z["user_ids"], z["ndcg"], z["recall"]


def main(seed: int = 42, loss_mode: str = "logloss") -> None:
    suffix = f"_{loss_mode}_{seed}"
    stats_uids, stats_ndcg, _ = load(f"catboost_p5_stats_only_real{suffix}")

    presets = ("content_int", "zq_int", "hsk_int", "codemf_int", "all_semantic")
    rows: list[dict] = []
    for preset in presets:
        a_name = f"catboost_p5_{preset}_real{suffix}"
        b_name = f"catboost_p5_{preset}_permuted{suffix}"
        if not (SAVED_DIR / a_name).exists():
            continue
        a_uids, a_n, _ = load(a_name)

        diff = a_n - stats_ndcg
        try:
            p_stats = wilcoxon(diff, alternative="greater").pvalue
        except ValueError:
            p_stats = float("nan")
        rows.append({
            "comparison": f"{preset} real vs stats_only",
            "mean_delta_ndcg10": float(diff.mean()),
            "p_value": float(p_stats),
            "n_users": int(a_uids.size),
        })

        if (SAVED_DIR / b_name).exists():
            b_uids, b_n, _ = load(b_name)
            assert np.array_equal(a_uids, b_uids)
            diff = a_n - b_n
            try:
                p_perm = wilcoxon(diff, alternative="greater").pvalue
            except ValueError:
                p_perm = float("nan")
            rows.append({
                "comparison": f"{preset} real vs permuted",
                "mean_delta_ndcg10": float(diff.mean()),
                "p_value": float(p_perm),
                "n_users": int(a_uids.size),
            })

    df = pl.DataFrame(rows)
    out = RESULTS_DIR / "stats_catboost_p5.csv"
    df.write_csv(out)
    print(f"Wrote {out} ({len(df)} rows)")
    print()
    print(df.to_pandas().to_string(index=False))


if __name__ == "__main__":
    main()
