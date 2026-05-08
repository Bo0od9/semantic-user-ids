"""Aggregate fusion runs that use HSK-Means codes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.utils.aggregator import aggregate_seeds, write_results_csv  # noqa: E402


def _collect(run_tpl: str, name: str, seeds: list[int]) -> pd.DataFrame:
    dirs = [SAVED_DIR / run_tpl.format(seed=s) for s in seeds]
    have = [d for d in dirs if (d / "metrics.json").exists()]
    missing = [d.name for d in dirs if not (d / "metrics.json").exists()]
    if missing:
        print(f"[warn] {name}: missing {missing}")
    if not have:
        return pd.DataFrame()
    return aggregate_seeds(have, model_name=name)


VARIANTS = [
    ("fusion_3_1_hskmeans_real_seed{seed}",
     "Fusion-3.1 HSKMeans learnable (real)",
     "exp_3_1_hskmeans_real.csv"),
    ("fusion_3_1_hskmeans_permuted_seed{seed}",
     "Fusion-3.1 HSKMeans learnable (permuted)",
     "exp_3_1_hskmeans_permuted.csv"),
    ("fusion_3_2_hskmeans_real_seed{seed}",
     "Fusion-3.2 HSKMeans frozen z_q (real)",
     "exp_3_2_hskmeans_real.csv"),
    ("fusion_3_2_hskmeans_permuted_seed{seed}",
     "Fusion-3.2 HSKMeans frozen z_q (permuted)",
     "exp_3_2_hskmeans_permuted.csv"),
]

BASELINE_VARIANTS = [
    ("fusion_3_1_real_seed{seed}",
     "Fusion-3.1 RQ-VAE learnable (real, baseline)",
     None),
    ("fusion_3_1_permuted_seed{seed}",
     "Fusion-3.1 RQ-VAE learnable (permuted, baseline)",
     None),
    ("fusion_3_2_seed{seed}",
     "Fusion-3.2 RQ-VAE frozen z_q (baseline)",
     None),
    ("sasrec_id_seed{seed}",
     "SASRec-ID (no codes)",
     None),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--with-baselines", action="store_true")
    args = ap.parse_args()

    frames: list[pd.DataFrame] = []
    for tpl, name, out in VARIANTS:
        f = _collect(tpl, name, args.seeds)
        if f.empty:
            continue
        if out:
            write_results_csv(RESULTS_DIR / out, [f])
        frames.append(f)

    if args.with_baselines:
        for tpl, name, _ in BASELINE_VARIANTS:
            f = _collect(tpl, name, args.seeds)
            if not f.empty:
                frames.append(f)

    if not frames:
        print("no runs to aggregate")
        return

    out = RESULTS_DIR / "exp_hskmeans_fusion.csv"
    write_results_csv(out, frames)
    print(f"wrote {out}")

    df = pd.read_csv(out)
    cols = [
        "model", "n_runs",
        "test/recall/10_mean", "test/recall/10_std",
        "test/ndcg/10_mean", "test/ndcg/10_std",
        "test/hitrate/10_mean",
        "test/recall/100_mean",
        "test/ndcg/100_mean",
        "test/coverage/10_mean",
    ]
    present = [c for c in cols if c in df.columns]
    print(df[present].to_string(index=False))


if __name__ == "__main__":
    main()
