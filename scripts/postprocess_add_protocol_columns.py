"""Add protocol-metadata columns to aggregated result CSVs."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


PROTOCOL_COLUMNS = (
    "eval_protocol",
    "eval_users",
    "seen_policy",
    "candidate_M",
    "code_budget_type",
    "uses_sasrec_score",
)

KEEP_PER_ROW = "<<KEEP_PER_ROW>>"


SPEC: dict[str, dict[str, str]] = {
    "results/semantic_compat_reranker.csv": dict(
        eval_protocol="P2",
        eval_users="1500",
        seen_policy="n/a",
        candidate_M="full_catalog",
        code_budget_type="mixed_see_substrate",
        uses_sasrec_score="false",
    ),
    "results/stats_semantic_compat_reranker.csv": dict(
        eval_protocol="P2",
        eval_users="1500",
        seen_policy="n/a",
        candidate_M="full_catalog",
        code_budget_type="mixed_see_substrate",
        uses_sasrec_score="false",
    ),
    "results/compat_candidate_generation.csv": dict(
        eval_protocol="P4",
        eval_users="8428",
        seen_policy=KEEP_PER_ROW,
        candidate_M="per_row_M_column",
        code_budget_type="leaf_cardinality_NOT_MATCHED",
        uses_sasrec_score="false",
    ),
    "results/compat_candidate_generation_keep_seen.csv": dict(
        eval_protocol="P4",
        eval_users="8428",
        seen_policy=KEEP_PER_ROW,
        candidate_M="per_row_M_column",
        code_budget_type="leaf_cardinality_NOT_MATCHED",
        uses_sasrec_score="false",
    ),
    "results/compat_candidate_generation_exclude_seen.csv": dict(
        eval_protocol="P4",
        eval_users="8428",
        seen_policy=KEEP_PER_ROW,
        candidate_M="per_row_M_column",
        code_budget_type="leaf_cardinality_NOT_MATCHED",
        uses_sasrec_score="false",
    ),
    "results/stats_compat_candidate_generation_keep_seen.csv": dict(
        eval_protocol="P4",
        eval_users="8428",
        seen_policy=KEEP_PER_ROW,
        candidate_M="per_row_M_column",
        code_budget_type="leaf_cardinality_NOT_MATCHED",
        uses_sasrec_score="false",
    ),
    "results/stats_compat_candidate_generation_exclude_seen.csv": dict(
        eval_protocol="P4",
        eval_users="8428",
        seen_policy=KEEP_PER_ROW,
        candidate_M="per_row_M_column",
        code_budget_type="leaf_cardinality_NOT_MATCHED",
        uses_sasrec_score="false",
    ),
    "results/stats_sprint5.csv": dict(
        eval_protocol="P2_or_P4_see_block",
        eval_users="1500_or_8428_see_block",
        seen_policy="n/a_for_P2_mixed_for_P4",
        candidate_M="full_catalog_for_P2_per_row_for_P4",
        code_budget_type="leaf_cardinality_NOT_MATCHED_louvain_vs_content",
        uses_sasrec_score="false",
    ),
    "results/stats_sprint6.csv": dict(
        eval_protocol="P2",
        eval_users="1500",
        seen_policy="n/a",
        candidate_M="full_catalog",
        code_budget_type="leaf_cardinality_within_prefix_variants",
        uses_sasrec_score="false",
    ),
    "results/stats_sprint7.csv": dict(
        eval_protocol=KEEP_PER_ROW,
        eval_users=KEEP_PER_ROW,
        seen_policy=KEEP_PER_ROW,
        candidate_M=KEEP_PER_ROW,
        code_budget_type=KEEP_PER_ROW,
        uses_sasrec_score=KEEP_PER_ROW,
    ),
    "results/stats_sprint7_k1024.csv": dict(
        eval_protocol=KEEP_PER_ROW,
        eval_users=KEEP_PER_ROW,
        seen_policy=KEEP_PER_ROW,
        candidate_M=KEEP_PER_ROW,
        code_budget_type=KEEP_PER_ROW,
        uses_sasrec_score=KEEP_PER_ROW,
    ),
    "results/sprint7_decisions.csv": dict(
        eval_protocol=KEEP_PER_ROW,
        eval_users=KEEP_PER_ROW,
        seen_policy=KEEP_PER_ROW,
        candidate_M=KEEP_PER_ROW,
        code_budget_type=KEEP_PER_ROW,
        uses_sasrec_score=KEEP_PER_ROW,
    ),
    "results/sprint7_decisions_k1024.csv": dict(
        eval_protocol=KEEP_PER_ROW,
        eval_users=KEEP_PER_ROW,
        seen_policy=KEEP_PER_ROW,
        candidate_M=KEEP_PER_ROW,
        code_budget_type=KEEP_PER_ROW,
        uses_sasrec_score=KEEP_PER_ROW,
    ),
    "results/stats_a2_compat_reranker.csv": dict(
        eval_protocol="P2_A2",
        eval_users="1500",
        seen_policy="n/a",
        candidate_M="full_catalog",
        code_budget_type="mixed_see_substrate",
        uses_sasrec_score="false",
    ),
    "results/a2_compat_reranker.csv": dict(
        eval_protocol="P2_A2",
        eval_users="1500",
        seen_policy="n/a",
        candidate_M="full_catalog",
        code_budget_type="mixed_see_substrate",
        uses_sasrec_score="false",
    ),
    "results/stats_pq_capacity_sweep.csv": dict(
        eval_protocol="P5_within_P2",
        eval_users="1500",
        seen_policy="n/a",
        candidate_M="full_catalog",
        code_budget_type="leaf_cardinality_matched_observed",
        uses_sasrec_score="false",
    ),
    "results/stats_flat_hsk_capacity_sweep.csv": dict(
        eval_protocol="P5_within_P2",
        eval_users="1500",
        seen_policy="n/a",
        candidate_M="full_catalog",
        code_budget_type="leaf_cardinality",
        uses_sasrec_score="false",
    ),
    "results/stats_graphsid_matched_budget.csv": dict(
        eval_protocol="P5_within_P2",
        eval_users="1500",
        seen_policy="n/a",
        candidate_M="full_catalog",
        code_budget_type="leaf_cardinality_matched_observed",
        uses_sasrec_score="false",
    ),
}


def _apply(path: Path, values: dict[str, str]) -> bool:
    if not path.exists():
        logger.warning("skip missing: %s", path)
        return False
    df = pl.read_csv(path)
    additions: list[pl.Expr] = []
    for col in PROTOCOL_COLUMNS:
        v = values.get(col, "n/a")
        if v == KEEP_PER_ROW:
            if col == "seen_policy" and "effective_seen_policy" in df.columns:
                additions.append(pl.col("effective_seen_policy").alias("seen_policy"))
            elif col in df.columns:
                additions.append(pl.col(col))
            else:
                additions.append(pl.lit("unknown").alias(col))
        else:
            additions.append(pl.lit(v).alias(col))
    df = df.with_columns(additions)
    other = [c for c in df.columns if c not in PROTOCOL_COLUMNS]
    df = df.select(other + list(PROTOCOL_COLUMNS))
    df.write_csv(path)
    logger.info("updated %s rows=%d", path, df.height)
    return True


def main() -> int:
    n_ok = 0
    n_skip = 0
    for rel, values in SPEC.items():
        path = REPO_ROOT / rel
        if _apply(path, values):
            n_ok += 1
        else:
            n_skip += 1
    logger.info("done: %d updated, %d skipped (missing)", n_ok, n_skip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
