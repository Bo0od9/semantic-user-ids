"""Paired Wilcoxon signed-rank tests for the weak-MF + semantic-codes positives."""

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


def _load_per_user(run_name: str, split: str) -> pd.DataFrame | None:
    path = SAVED_DIR / run_name / "per_user.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path).filter(pl.col("split") == split).to_pandas()
    df = df.set_index("uid")[["recall", "ndcg"]]
    df.columns = [f"{c}@10" for c in df.columns]
    return df


def _collect_pooled(template: str, seeds: list[int], split: str) -> pd.DataFrame:
    """Per-uid metrics averaged across seeds (paired-test fix, P4)."""
    from scripts.utils.per_user_aggregate import aggregate_per_user_means

    frames = []
    for s in seeds:
        df = _load_per_user(template.format(seed=s), split=split)
        if df is None:
            print(f"[warn] missing per_user for seed={s} ({template})")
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
    (
        "#W1",
        "BPRMF HSK real     > BPRMF HSK permuted_uidstable",
        "weak_bprmf_learnable_real_seed{seed}",
        "weak_bprmf_learnable_permuted_uidstable_seed{seed}",
        "greater",
    ),
    (
        "#W2",
        "FPMC  HSK real     > FPMC  HSK permuted_uidstable",
        "weak_fpmc_learnable_real_seed{seed}",
        "weak_fpmc_learnable_permuted_uidstable_seed{seed}",
        "greater",
    ),
    (
        "#W3",
        "BPRMF RQ-VAE real  > BPRMF RQ-VAE permuted_uidstable",
        "weak_rqvae_bprmf_learnable_real_seed{seed}",
        "weak_rqvae_bprmf_learnable_permuted_uidstable_seed{seed}",
        "greater",
    ),
    (
        "#W4",
        "FPMC  RQ-VAE real  > FPMC  RQ-VAE permuted_uidstable",
        "weak_rqvae_fpmc_learnable_real_seed{seed}",
        "weak_rqvae_fpmc_learnable_permuted_uidstable_seed{seed}",
        "greater",
    ),
    (
        "#W5",
        "BPRMF HSK real     > BPRMF RQ-VAE real",
        "weak_bprmf_learnable_real_seed{seed}",
        "weak_rqvae_bprmf_learnable_real_seed{seed}",
        "greater",
    ),
    (
        "#W6",
        "FPMC  HSK real     > FPMC  RQ-VAE real",
        "weak_fpmc_learnable_real_seed{seed}",
        "weak_rqvae_fpmc_learnable_real_seed{seed}",
        "greater",
    ),
    (
        "#W7",
        "BPRMF HSK real     > BPRMF (no codes)",
        "weak_bprmf_learnable_real_seed{seed}",
        "weak_bprmf_none_none_seed{seed}",
        "greater",
    ),
    (
        "#W8",
        "FPMC  HSK real     > FPMC  (no codes)",
        "weak_fpmc_learnable_real_seed{seed}",
        "weak_fpmc_none_none_seed{seed}",
        "greater",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--output", type=Path, default=RESULTS_DIR / "stats_weak_models.csv")
    args = ap.parse_args()

    rows = []
    for pair_id, desc, a_tpl, b_tpl, alt in PAIRS:
        a = _collect_pooled(a_tpl, args.seeds, args.split)
        b = _collect_pooled(b_tpl, args.seeds, args.split)
        if a.empty or b.empty:
            print(f"[skip] {pair_id}: missing runs")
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
        print("no stats computed")
        return

    df = pd.DataFrame(rows)
    n_tests = len(df)
    df["p_bonferroni"] = (df["p_value"] * n_tests).clip(upper=1.0)
    df["reject_at_0.05"] = df["p_bonferroni"] < 0.05

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}")
    cols = ["pair", "description", "metric", "n_users", "mean_delta", "p_value", "p_bonferroni", "reject_at_0.05"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
