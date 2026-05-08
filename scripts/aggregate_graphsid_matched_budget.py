"""Aggregate matched-budget GraphSID metrics."""

from __future__ import annotations

import argparse
import json
import logging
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
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "graphsid_matched_budget.csv")
    args = p.parse_args()

    rows: list[dict] = []
    for run_dir in sorted((REPO_ROOT / "saved").glob("catboost_compat_*__matched_seed*")):
        m_path = run_dir / "metrics.json"
        if not m_path.exists():
            continue
        with m_path.open() as fh:
            m = json.load(fh)
        name = run_dir.name
        seed = int(name.split("_seed")[-1])
        substrate = "?"
        if "__substrate_" in name:
            substrate = name.split("__substrate_")[1].split("__matched")[0]
        rows.append({
            "run_name": name,
            "substrate": substrate,
            "variant": m.get("variant", "?"),
            "seed": seed,
            "ndcg_at_10": m["metrics"]["ndcg"]["10"],
            "recall_at_10": m["metrics"]["recall"]["10"],
            "n_eval_users": int(m.get("n_eval_users", 0)),
        })

    references = [
        ("catboost_compat_compat_strong_compat_real__substrate_louvain_seed{seed}",
         "louvain_default_res1p0", "compat_real"),
        ("catboost_compat_compat_strong_compat_permuted_user__substrate_louvain_seed{seed}",
         "louvain_default_res1p0", "compat_permuted_user"),
        ("catboost_compat_compat_strong_compat_real_seed{seed}",
         "content_hsk_B1688_m5", "compat_real"),
        ("catboost_compat_compat_strong_compat_permuted_user_seed{seed}",
         "content_hsk_B1688_m5", "compat_permuted_user"),
    ]
    for tmpl, substrate, variant in references:
        for seed in (42, 43, 44):
            run_path = REPO_ROOT / "saved" / tmpl.format(seed=seed)
            m_path = run_path / "metrics.json"
            if not m_path.exists():
                continue
            with m_path.open() as fh:
                m = json.load(fh)
            rows.append({
                "run_name": run_path.name,
                "substrate": substrate,
                "variant": variant,
                "seed": seed,
                "ndcg_at_10": m["metrics"]["ndcg"]["10"],
                "recall_at_10": m["metrics"]["recall"]["10"],
                "n_eval_users": int(m.get("n_eval_users", 0)),
            })

    if not rows:
        logger.error("no rows")
        return 1
    df = pl.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.out)
    summary = (
        df.group_by(["substrate", "variant"])
        .agg([
            pl.col("ndcg_at_10").mean().alias("ndcg_at_10_mean"),
            pl.col("seed").len().alias("n_seeds"),
        ])
        .sort(["substrate", "variant"])
    )
    print(summary)
    logger.info("wrote %s (%d rows)", args.out.relative_to(REPO_ROOT), df.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
