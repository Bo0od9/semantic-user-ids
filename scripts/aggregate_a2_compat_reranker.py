"""Aggregate metrics for the corrected-candidate compatibility reranker."""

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

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SUBSTRATE_BASELINE_PATTERNS: dict[str, tuple[str, str]] = {
    "content_hsk": (
        "catboost_compat_compat_strong_{variant}_seed{seed}",
        "catboost_compat_compat_strong_{variant}__substrate_content_hsk__a2_seed{seed}",
    ),
    "n2v": (
        "catboost_compat_compat_strong_{variant}__substrate_n2v_seed{seed}",
        "catboost_compat_compat_strong_{variant}__substrate_n2v__a2_seed{seed}",
    ),
    "louvain": (
        "catboost_compat_compat_strong_{variant}__substrate_louvain_seed{seed}",
        "catboost_compat_compat_strong_{variant}__substrate_louvain__a2_seed{seed}",
    ),
    "flat_K1024": (
        "catboost_compat_compat_flat_strong_{variant}__substrate_flat_K1024_seed{seed}",
        "catboost_compat_compat_flat_strong_{variant}__substrate_flat_K1024__a2_seed{seed}",
    ),
}
VARIANTS = ("compat_real", "compat_permuted_user")
SEEDS = (42, 43, 44)


def _load_metrics(run_name: str) -> dict | None:
    path = REPO_ROOT / "saved" / run_name / "metrics.json"
    if not path.exists():
        return None
    with path.open() as fh:
        return json.load(fh)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "a2_compat_reranker.csv")
    args = p.parse_args()

    rows: list[dict] = []
    for substrate, (baseline_pat, a2_pat) in SUBSTRATE_BASELINE_PATTERNS.items():
        for variant in VARIANTS:
            for seed in SEEDS:
                baseline_run = baseline_pat.format(variant=variant, seed=seed)
                a2_run = a2_pat.format(variant=variant, seed=seed)
                m_baseline = _load_metrics(baseline_run)
                m_a2 = _load_metrics(a2_run)
                if m_baseline is None or m_a2 is None:
                    logger.warning(
                        "missing: substrate=%s variant=%s seed=%d (baseline=%s a2=%s)",
                        substrate, variant, seed,
                        m_baseline is not None, m_a2 is not None,
                    )
                    continue
                rows.append({
                    "substrate": substrate,
                    "variant": variant,
                    "seed": seed,
                    "protocol": "train_only",
                    "run_name": baseline_run,
                    "ndcg_at_10": m_baseline["metrics"]["ndcg"]["10"],
                    "recall_at_10": m_baseline["metrics"]["recall"]["10"],
                    "ndcg_at_100": m_baseline["metrics"]["ndcg"]["100"],
                    "recall_at_100": m_baseline["metrics"]["recall"]["100"],
                })
                rows.append({
                    "substrate": substrate,
                    "variant": variant,
                    "seed": seed,
                    "protocol": "a2",
                    "run_name": a2_run,
                    "ndcg_at_10": m_a2["metrics"]["ndcg"]["10"],
                    "recall_at_10": m_a2["metrics"]["recall"]["10"],
                    "ndcg_at_100": m_a2["metrics"]["ndcg"]["100"],
                    "recall_at_100": m_a2["metrics"]["recall"]["100"],
                })

    if not rows:
        logger.error("no rows aggregated; check saved/ paths")
        return 1
    df = pl.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.out)
    logger.info("wrote %s (%d rows)", args.out.relative_to(REPO_ROOT), df.height)

    summary = (
        df.group_by(["substrate", "variant", "protocol"])
        .agg([
            pl.col("ndcg_at_10").mean().alias("ndcg_at_10_mean"),
            pl.col("ndcg_at_10").std(ddof=1).alias("ndcg_at_10_std"),
        ])
        .sort(["substrate", "variant", "protocol"])
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
