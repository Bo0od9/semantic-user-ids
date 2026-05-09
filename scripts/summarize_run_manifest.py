"""Print a current summary of ``results/run_manifest.csv``."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

DEFAULT_MANIFEST = Path("results/run_manifest.csv")
DEFAULT_OUTPUT = Path("results/run_manifest_summary.txt")


def _format_summary(df: pl.DataFrame, top_n: int) -> str:
    n_rows = df.height
    n_cols = df.width

    status_counts = (
        df.group_by("manifest_status")
        .agg(pl.len().alias("n"))
        .sort("n", descending=True)
    )

    top_exps = (
        df.group_by("experiment_id")
        .agg(pl.len().alias("n"))
        .sort("n", descending=True)
        .head(top_n)
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = []
    lines.append(f"run_manifest.csv summary ({timestamp})")
    lines.append(f"total rows: {n_rows}")
    lines.append(f"columns:    {n_cols}")
    lines.append("")
    lines.append("manifest_status breakdown:")
    full_n = 0
    for row in status_counts.iter_rows(named=True):
        status = row["manifest_status"]
        n = row["n"]
        pct = 100.0 * n / n_rows
        lines.append(f"  {status:<24} {n:>6}  ({pct:5.1f}%)")
        if status == "full":
            full_n = n
    non_full = n_rows - full_n
    lines.append("")
    lines.append(f"full: {full_n}    non-full (legacy + active): {non_full}")
    lines.append("")
    lines.append(f"top {top_n} experiments by run count:")
    for row in top_exps.iter_rows(named=True):
        lines.append(f"  {row['experiment_id']:<32} {row['n']:>5}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="path to run_manifest.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="path to write text summary",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="number of top experiments to list",
    )
    args = parser.parse_args()

    df = pl.read_csv(args.manifest)
    summary = _format_summary(df, args.top)

    print(summary, end="")
    args.out.write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()
