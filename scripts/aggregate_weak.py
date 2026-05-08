"""Aggregate weak-model runs for the hskmeans/RQ-VAE + codes experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.utils.aggregator import aggregate_seeds, write_results_csv  # noqa: E402

ARCHS = ["bprmf", "fpmc", "twotower", "mlpranker", "neumf"]


def _collect(run_tpl: str, name: str, seeds: list[int]) -> pd.DataFrame:
    dirs = [SAVED_DIR / run_tpl.format(seed=s) for s in seeds]
    have = [d for d in dirs if (d / "metrics.json").exists()]
    missing = [d.name for d in dirs if not (d / "metrics.json").exists()]
    if missing:
        print(f"[warn] {name}: missing {missing}")
    if not have:
        return pd.DataFrame()
    return aggregate_seeds(have, model_name=name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument(
        "--permuted-variant",
        choices=["permuted", "permuted_uidstable"],
        default="permuted_uidstable",
        help="Which permuted-control run suffix to aggregate.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "exp_weak_models.csv",
        help="Output CSV path.",
    )
    args = ap.parse_args()

    frames: list[pd.DataFrame] = []

    for arch in ARCHS:
        f = _collect(
            f"weak_{arch}_none_none_seed{{seed}}",
            f"{arch}  (no codes)",
            args.seeds,
        )
        if not f.empty:
            frames.append(f)

    for arch in ARCHS:
        for variant in ("real", args.permuted_variant):
            f = _collect(
                f"weak_{arch}_learnable_{variant}_seed{{seed}}",
                f"{arch}  hskmeans learnable/{variant}",
                args.seeds,
            )
            if not f.empty:
                frames.append(f)
    for variant in ("real", args.permuted_variant):
        f = _collect(
            f"weak_mlpranker_concat_{variant}_seed{{seed}}",
            f"mlpranker  hskmeans concat/{variant}",
            args.seeds,
        )
        if not f.empty:
            frames.append(f)

    for arch in ARCHS:
        for variant in ("real", args.permuted_variant):
            f = _collect(
                f"weak_rqvae_{arch}_learnable_{variant}_seed{{seed}}",
                f"{arch}  rqvae learnable/{variant}",
                args.seeds,
            )
            if not f.empty:
                frames.append(f)
    for variant in ("real", args.permuted_variant):
        f = _collect(
            f"weak_rqvae_mlpranker_concat_{variant}_seed{{seed}}",
            f"mlpranker  rqvae concat/{variant}",
            args.seeds,
        )
        if not f.empty:
            frames.append(f)

    if not frames:
        print("no weak runs found to aggregate")
        return

    out_path = args.output
    if not out_path.is_absolute():
        out_path = RESULTS_DIR / out_path
    write_results_csv(out_path, frames)
    print(f"wrote {out_path}")

    df = pd.read_csv(out_path)
    cols = [
        "model", "n_runs",
        "test/ndcg/10_mean", "test/ndcg/10_std",
        "test/recall/10_mean", "test/recall/10_std",
        "test/hitrate/10_mean",
        "test/recall/100_mean",
        "test/ndcg/100_mean",
    ]
    present = [c for c in cols if c in df.columns]
    print(df[present].to_string(index=False))


if __name__ == "__main__":
    main()
