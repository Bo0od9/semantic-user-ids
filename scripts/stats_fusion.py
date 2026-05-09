"""Paired Wilcoxon signed-rank tests for the pre-specified fusion pairs."""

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


def _load_per_user(run_name: str, split: str = "test") -> pd.DataFrame | None:
    path = SAVED_DIR / run_name / "per_user.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path).filter(pl.col("split") == split).to_pandas()
    df = df.set_index("uid")[["recall", "ndcg"]]
    df.columns = [f"{c}@10" for c in df.columns]
    return df


def _paired_wilcoxon(
    a_df: pd.DataFrame,
    b_df: pd.DataFrame,
    alternative: str = "greater",
) -> dict[str, dict[str, float]]:
    """One-sided Wilcoxon signed-rank: ``alternative='greater'`` tests H1: a > b."""
    common = a_df.index.intersection(b_df.index)
    stats: dict[str, dict[str, float]] = {}
    for metric in a_df.columns:
        diff = a_df.loc[common, metric] - b_df.loc[common, metric]
        non_zero = diff[diff != 0]
        if len(non_zero) == 0:
            stats[metric] = {
                "n_users": int(len(common)),
                "n_nonzero": 0,
                "mean_delta": float(diff.mean()),
                "W": float("nan"),
                "p_value": float("nan"),
            }
            continue
        w, p = wilcoxon(a_df.loc[common, metric], b_df.loc[common, metric], alternative=alternative)
        stats[metric] = {
            "n_users": int(len(common)),
            "n_nonzero": int(len(non_zero)),
            "mean_delta": float(diff.mean()),
            "W": float(w),
            "p_value": float(p),
        }
    return stats


def _collect_pooled(run_slug_template: str, seeds: list[int], split: str) -> pd.DataFrame:
    """Per-uid metrics averaged across seeds (paired-test fix, P4)."""
    from scripts.utils.per_user_aggregate import aggregate_per_user_means

    frames = []
    for s in seeds:
        df = _load_per_user(run_slug_template.format(seed=s), split=split)
        if df is None:
            print(f"[warn] missing per_user.parquet for seed={s} ({run_slug_template})")
            continue
        df = df.assign(seed=s)
        df.index = pd.MultiIndex.from_arrays([[s] * len(df), df.index], names=["seed", "uid"])
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    pooled = pd.concat(frames)
    return aggregate_per_user_means(pooled, cols=("recall@10", "ndcg@10"))


PAIRS = [
    ("#2", "SASRec-ID          < Fusion-3.1 real",     "fusion_3_1_real_seed{seed}",     "sasrec_id_seed{seed}",          "greater"),
    ("#3", "Fusion-3.1 permuted < Fusion-3.1 real",    "fusion_3_1_real_seed{seed}",     "fusion_3_1_permuted_seed{seed}", "greater"),
    ("#4", "Fusion-3.1 PCA k=12 < Fusion-3.1 real",    "fusion_3_1_real_seed{seed}",     "fusion_3_1_pca_k12_seed{seed}", "greater"),
    ("#5", "Fusion-3.2 z_q      < Fusion-3.1 real",    "fusion_3_1_real_seed{seed}",     "fusion_3_2_seed{seed}",         "greater"),
    ("#J1", "SASRec-ID          < Fusion-3.2 joint",   "fusion_3_2_joint_seed{seed}",    "sasrec_id_seed{seed}",          "greater"),
    ("#J2", "Fusion-3.2 base    < Fusion-3.2 joint",   "fusion_3_2_joint_seed{seed}",    "fusion_3_2_seed{seed}",         "greater"),
    ("#R1", "SASRec-ID          < Fusion-3.2 residual","fusion_3_2_residual_seed{seed}", "sasrec_id_seed{seed}",          "greater"),
    ("#R2", "Fusion-3.2 base    < Fusion-3.2 residual","fusion_3_2_residual_seed{seed}", "fusion_3_2_seed{seed}",         "greater"),
    ("#U1", "SASRec-ID          < Joint unfrozen",     "rqvae_joint_unfrozen_seed{seed}","sasrec_id_seed{seed}",          "greater"),
    ("#U2", "Fusion-3.2 base    < Joint unfrozen",     "rqvae_joint_unfrozen_seed{seed}","fusion_3_2_seed{seed}",         "greater"),
    ("#U3", "Fusion-3.2 joint   < Joint unfrozen",     "rqvae_joint_unfrozen_seed{seed}","fusion_3_2_joint_seed{seed}",   "greater"),
    ("#U1λ0.1", "SASRec-ID < Joint unfrozen (λ=0.1)",  "rqvae_joint_unfrozen_lr0_1_seed{seed}", "sasrec_id_seed{seed}",     "greater"),
    ("#U1λ10",  "SASRec-ID < Joint unfrozen (λ=10.0)", "rqvae_joint_unfrozen_lr10_0_seed{seed}","sasrec_id_seed{seed}",     "greater"),
    ("#A1", "SASRec-ID < SASRec-ID FT (no codes)",     "sasrec_id_ft_seed{seed}",        "sasrec_id_seed{seed}",          "greater"),
    ("#A2", "SASRec-ID FT < Joint unfrozen (codes help?)", "rqvae_joint_unfrozen_seed{seed}", "sasrec_id_ft_seed{seed}",      "greater"),
    ("#A3", "Joint unfrozen < SASRec-ID FT (codes hurt?)", "sasrec_id_ft_seed{seed}",        "rqvae_joint_unfrozen_seed{seed}","greater"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    args = parser.parse_args()

    rows = []
    for pair_id, desc, a_slug, b_slug, alt in PAIRS:
        a_pooled = _collect_pooled(a_slug, args.seeds, args.split)
        b_pooled = _collect_pooled(b_slug, args.seeds, args.split)
        if a_pooled.empty or b_pooled.empty:
            print(f"[skip] {pair_id}: missing runs ({a_slug} or {b_slug})")
            continue
        stats = _paired_wilcoxon(a_pooled[["recall@10", "ndcg@10"]], b_pooled[["recall@10", "ndcg@10"]], alternative=alt)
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
        print("no stats computed")
        return

    df = pd.DataFrame(rows)
    n_tests = len(df)
    df["p_bonferroni"] = (df["p_value"] * n_tests).clip(upper=1.0)
    df["reject_at_0.05"] = df["p_bonferroni"] < 0.05

    out_path = RESULTS_DIR / f"stats_exp_3_1_{args.split}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"wrote {out_path}")
    cols = ["pair", "description", "metric", "n_users", "mean_delta", "p_value", "p_bonferroni", "reject_at_0.05"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
