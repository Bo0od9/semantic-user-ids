"""Aggregate the tuned no-code BPRMF baseline sweep metrics."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "weak_tuned_baselines.csv")
    args = p.parse_args()

    rows: list[dict] = []
    for run_dir in sorted((REPO_ROOT / "saved").glob("d5_bprmf_none_d*_lr*_seed*")):
        m_path = run_dir / "metrics.json"
        if not m_path.exists():
            continue
        with m_path.open() as fh:
            m = json.load(fh)
        name = run_dir.name
        match = re.match(r"d5_bprmf_none_d(\d+)_lr(\w+)_seed(\d+)", name)
        if not match:
            continue
        d_model = int(match.group(1))
        lr_tag = match.group(2)
        seed = int(match.group(3))
        ndcg10_val = None
        ndcg10_test = None
        if "val" in m:
            ndcg10_val = (m["val"].get("ndcg") or {}).get("10") or (m["val"].get("ndcg") or {}).get(10)
        if "test" in m:
            ndcg10_test = (m["test"].get("ndcg") or {}).get("10") or (m["test"].get("ndcg") or {}).get(10)
        if ndcg10_val is None and "metrics" in m:
            ndcg10_val = (m["metrics"].get("ndcg") or {}).get("10") or (m["metrics"].get("ndcg") or {}).get(10)
        rows.append({
            "run_name": name,
            "d_model": d_model,
            "lr_tag": lr_tag,
            "seed": seed,
            "ndcg10_val": ndcg10_val,
            "ndcg10_test": ndcg10_test,
        })

    if not rows:
        logger.error("no rows")
        return 1
    df = pl.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.out)

    summary_val = (
        df.group_by(["d_model", "lr_tag"])
        .agg([
            pl.col("ndcg10_val").mean().alias("ndcg10_val_mean"),
            pl.col("ndcg10_val").std(ddof=1).fill_null(0.0).alias("ndcg10_val_std"),
            pl.col("ndcg10_test").mean().alias("ndcg10_test_mean"),
            pl.col("ndcg10_test").std(ddof=1).fill_null(0.0).alias("ndcg10_test_std"),
            pl.col("seed").len().alias("n_seeds"),
        ])
        .sort("ndcg10_val_mean", descending=True)
    )
    print("Sweep summary (sorted by ndcg10_val_mean):")
    print(summary_val)
    if summary_val.height > 0:
        best = summary_val.row(0, named=True)
        print(
            f"\nBest cell: d_model={best['d_model']} lr_tag={best['lr_tag']} "
            f"ndcg10_val_mean={best['ndcg10_val_mean']:.5f}"
        )

    summary_out = args.out.with_name(args.out.stem + "_summary.csv")
    summary_val.write_csv(summary_out)
    logger.info(
        "wrote %s (%d rows) and %s (%d cells)",
        args.out.relative_to(REPO_ROOT), df.height,
        summary_out.relative_to(REPO_ROOT), summary_val.height,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
