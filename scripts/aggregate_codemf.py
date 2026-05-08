"""Aggregate CodeOnlyMF results across seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.utils.aggregator import aggregate_seeds, write_results_csv  # noqa: E402


def _collect_variant(
    run_slug_template: str,
    display_name: str,
    seeds: list[int],
) -> pd.DataFrame:
    run_dirs = [SAVED_DIR / run_slug_template.format(seed=s) for s in seeds]
    existing = [d for d in run_dirs if (d / "metrics.json").exists()]
    missing = [d for d in run_dirs if not (d / "metrics.json").exists()]
    if missing:
        print(f"[warn] {display_name}: missing {[d.name for d in missing]}")
    if not existing:
        return pd.DataFrame()
    return aggregate_seeds(existing, model_name=display_name)


VARIANTS = [
    ("mostpop",                      "MostPop (baseline)",       [0]),
    ("random_seed{seed}",            "Random (baseline)",        None),
    ("sasrec_id_seed{seed}",         "SASRec-ID (baseline)",     None),
    ("codemf_3_7_seed{seed}",        "CodeOnlyMF (exp 3.7)",     None),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    frames: list[pd.DataFrame] = []
    for slug, name, fixed in VARIANTS:
        seeds = fixed if fixed is not None else args.seeds
        if "{seed}" not in slug:
            run_dir = SAVED_DIR / slug
            if (run_dir / "metrics.json").exists():
                frame = aggregate_seeds([run_dir], model_name=name)
            else:
                print(f"[warn] {name}: missing {run_dir.name}")
                frame = pd.DataFrame()
        else:
            frame = _collect_variant(slug, name, list(seeds))
        if not frame.empty:
            frames.append(frame)

    if not frames:
        print("no runs to aggregate")
        return

    combined_path = RESULTS_DIR / "exp_3_7.csv"
    write_results_csv(combined_path, frames)
    print(f"wrote {combined_path}")

    df = pd.read_csv(combined_path)
    cols = [
        "model", "n_runs",
        "test/recall/10_mean", "test/recall/10_std",
        "test/ndcg/10_mean",   "test/ndcg/10_std",
        "test/hitrate/10_mean",
        "test/recall/100_mean",
        "test/coverage/100_mean",
    ]
    present = [c for c in cols if c in df.columns]
    print(df[present].to_string(index=False))


if __name__ == "__main__":
    main()
