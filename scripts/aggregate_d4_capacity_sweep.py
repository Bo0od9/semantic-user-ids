"""Aggregate capacity-sweep metrics."""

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


def _extract_substrate(run_name: str) -> str:
    m = re.search(r"__substrate_(\w+?)_seed", run_name)
    return m.group(1) if m else "?"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-flat", type=Path, default=REPO_ROOT / "results" / "flat_hsk_capacity_sweep.csv")
    p.add_argument("--out-pq", type=Path, default=REPO_ROOT / "results" / "pq_capacity_sweep.csv")
    p.add_argument("--out-codemf", type=Path, default=REPO_ROOT / "results" / "codemf_flat_capacity_sweep.csv")
    args = p.parse_args()

    flat_rows: list[dict] = []
    pq_rows: list[dict] = []
    codemf_rows: list[dict] = []

    for run_dir in sorted((REPO_ROOT / "saved").glob("catboost_compat_compat_*__substrate_*_seed*")):
        name = run_dir.name
        if "__a2_" in name or "__matched_" in name:
            continue
        m_path = run_dir / "metrics.json"
        if not m_path.exists():
            continue
        with m_path.open() as fh:
            m = json.load(fh)
        substrate = _extract_substrate(name)
        seed = int(name.split("_seed")[-1])
        row = {
            "run_name": name,
            "substrate": substrate,
            "variant": m.get("variant", "?"),
            "preset": m.get("feature_preset"),
            "seed": seed,
            "ndcg_at_10": m["metrics"]["ndcg"]["10"],
            "recall_at_10": m["metrics"]["recall"]["10"],
            "n_eval_users": int(m.get("n_eval_users", 0)),
        }
        if substrate.startswith("flat_K"):
            row["K"] = int(substrate[len("flat_K"):])
            flat_rows.append(row)
        elif substrate.startswith("pq_M"):
            mm = re.match(r"pq_M(\d+)K(\d+)", substrate)
            if mm:
                row["M"] = int(mm.group(1))
                row["K"] = int(mm.group(2))
            pq_rows.append(row)
        elif substrate in ("flat_K1024_default", ""):
            pass

    for run_dir in sorted((REPO_ROOT / "saved").glob("codemf_flat_kmeans_K*_seed*")):
        m_path = run_dir / "metrics.json"
        if not m_path.exists():
            continue
        with m_path.open() as fh:
            m = json.load(fh)
        name = run_dir.name
        seed = int(name.split("_seed")[-1])
        K_str = name.replace("codemf_flat_kmeans_K", "").split("_seed")[0]
        try:
            K = int(K_str)
        except ValueError:
            continue
        ndcg10 = None
        if "test" in m and isinstance(m["test"], dict):
            ndcg = m["test"].get("ndcg") or {}
            ndcg10 = ndcg.get("10") or ndcg.get(10)
        if ndcg10 is None and "metrics" in m:
            ndcg = (m.get("metrics") or {}).get("ndcg") or {}
            ndcg10 = ndcg.get("10") or ndcg.get(10)
        codemf_rows.append({
            "run_name": name,
            "K": K,
            "seed": seed,
            "ndcg_at_10": ndcg10,
        })

    args.out_flat.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(flat_rows).write_csv(args.out_flat) if flat_rows else None
    pl.DataFrame(pq_rows).write_csv(args.out_pq) if pq_rows else None
    pl.DataFrame(codemf_rows).write_csv(args.out_codemf) if codemf_rows else None

    if flat_rows:
        df = pl.DataFrame(flat_rows)
        summary = df.group_by(["K", "variant"]).agg([
            pl.col("ndcg_at_10").mean().alias("ndcg_at_10_mean"),
            pl.col("seed").len().alias("n_seeds"),
        ]).sort(["K", "variant"])
        print("Flat K reranker summary:")
        print(summary)
    if pq_rows:
        df = pl.DataFrame(pq_rows)
        summary = df.group_by(["M", "K", "variant"]).agg([
            pl.col("ndcg_at_10").mean().alias("ndcg_at_10_mean"),
            pl.col("seed").len().alias("n_seeds"),
        ]).sort(["M", "K", "variant"])
        print("PQ reranker summary:")
        print(summary)
    if codemf_rows:
        df = pl.DataFrame(codemf_rows)
        print("CodeOnlyMF summary:")
        print(df.group_by(["K"]).agg([
            pl.col("ndcg_at_10").mean().alias("ndcg_at_10_mean"),
            pl.col("seed").len().alias("n_seeds"),
        ]).sort(["K"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
