"""Aggregate SASRec-score reranker metrics."""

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


def _derive_cohort_type(cohort: str) -> str:
    if cohort == "full_test":
        return "full_test"
    if cohort == "1500_diagnostic":
        return "diagnostic_1500"
    return f"unknown_{cohort}"


def _derive_ranking_mode(variant: str) -> str:
    if variant == "sasrec_only_order":
        return "original_sasrec_order"
    return "catboost_rerank"


def _derive_eval_protocol(cohort_type: str, ranking_mode: str) -> str:
    if cohort_type == "full_test" and ranking_mode == "original_sasrec_order":
        return "P1_full_catalog_sasrec"
    if cohort_type == "diagnostic_1500" and ranking_mode == "original_sasrec_order":
        return "P3_diagnostic_sasrec_baseline"
    if cohort_type == "diagnostic_1500" and ranking_mode == "catboost_rerank":
        return "P3_diagnostic_catboost_rerank"
    return f"unknown_{cohort_type}_{ranking_mode}"


def _derive_eval_user_selection(cohort_type: str) -> str:
    if cohort_type == "full_test":
        return "all_test_users"
    if cohort_type == "diagnostic_1500":
        return "fixed_diagnostic_cohort"
    return f"unknown_{cohort_type}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    default_out = REPO_ROOT / "results" / "sasrec_compat_reranker.csv"
    p.add_argument("--out", type=Path, default=default_out)
    p.add_argument(
        "--allow-overwrite-mixed",
        action="store_true",
        help=(
            "Allow overwriting an existing CSV that contains rows from"
            " multiple sasrec_score_state_source values (split_aware +"
            " legacy_first_available). Without this flag the script refuses"
            " to overwrite to prevent silent loss of split_aware or legacy"
            " rows when re-aggregating a partial saved/ tree."
        ),
    )
    args = p.parse_args()

    if (
        args.out.resolve() == default_out.resolve()
        and args.out.exists()
        and not args.allow_overwrite_mixed
    ):
        try:
            import csv as _csv
            with args.out.open() as _f:
                _reader = _csv.DictReader(_f)
                _states = {r.get("sasrec_score_state_source", "?") for r in _reader}
        except Exception:
            _states = set()
        if len(_states) > 1:
            logger.error(
                "Refusing to overwrite %s — existing CSV contains mixed "
                "sasrec_score_state_source values %s. Re-run with "
                "--allow-overwrite-mixed if you understand that legacy rows "
                "may be lost, or pass --out to a fresh filename.",
                args.out.relative_to(REPO_ROOT),
                sorted(_states),
            )
            return 2

    rows: list[dict] = []
    for run_dir in sorted((REPO_ROOT / "saved").glob("sasrec_compat_reranker__variant_*")):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        with metrics_path.open() as fh:
            m = json.load(fh)
        run_name = m.get("run_name", run_dir.name)
        variant = m.get("variant", "?")
        top_M = int(m.get("top_M", 0))
        cohort = m.get("cohort", "?")
        seed = run_dir.name.split("_seed")[-1]
        try:
            seed = int(seed)
        except Exception:
            continue
        cr_dict = m["metrics"].get("candidate_recall", {})
        candidate_recall_at_M = cr_dict.get(str(top_M))
        if candidate_recall_at_M is None:
            candidate_recall_at_M = cr_dict.get(top_M)
        cohort_type = _derive_cohort_type(cohort)
        ranking_mode = _derive_ranking_mode(variant)
        eval_protocol = _derive_eval_protocol(cohort_type, ranking_mode)
        eval_user_selection = _derive_eval_user_selection(cohort_type)
        n_eval_users = int(m.get("n_eval_users", 0))
        sasrec_score_state_source = m.get(
            "sasrec_score_state_source", "legacy_first_available"
        )
        if ranking_mode == "catboost_rerank":
            code_budget_type = "mixed_see_substrate"
            uses_sasrec_score = "true"
        else:
            code_budget_type = "n/a_baseline_no_codes"
            uses_sasrec_score = "n/a_baseline"
        rows.append({
            "run_name": run_name,
            "variant": variant,
            "top_M": top_M,
            "cohort": cohort,
            "cohort_type": cohort_type,
            "ranking_mode": ranking_mode,
            "eval_protocol": eval_protocol,
            "eval_user_selection": eval_user_selection,
            "sasrec_score_state_source": sasrec_score_state_source,
            "use_a2_listens": bool(m.get("use_a2_listens", False)),
            "seed": seed,
            "feature_preset": m.get("feature_preset"),
            "compat_variant_tag": m.get("compat_variant_tag", "none"),
            "n_eval_users": n_eval_users,
            "ndcg_at_10": m["metrics"]["ndcg"]["10"],
            "ndcg_at_100": m["metrics"]["ndcg"]["100"],
            "recall_at_10": m["metrics"]["recall"]["10"],
            "recall_at_100": m["metrics"]["recall"]["100"],
            "hitrate_at_10": m["metrics"]["hitrate"]["10"],
            "candidate_recall_at_M": candidate_recall_at_M,
            "eval_users": str(n_eval_users),
            "seen_policy": "n/a",
            "candidate_M": "topM_SASRec_see_run_name",
            "code_budget_type": code_budget_type,
            "uses_sasrec_score": uses_sasrec_score,
        })

    if not rows:
        logger.error("no rows found in saved/")
        return 1
    df = pl.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.out)
    logger.info("wrote %s (%d rows)", args.out.relative_to(REPO_ROOT), df.height)

    summary = (
        df.group_by([
            "variant", "top_M", "cohort_type", "ranking_mode",
            "sasrec_score_state_source",
        ])
        .agg([
            pl.col("ndcg_at_10").mean().alias("ndcg_at_10_mean"),
            pl.col("ndcg_at_10").std(ddof=1).alias("ndcg_at_10_std"),
            pl.col("n_eval_users").max().alias("n_eval_users"),
            pl.col("seed").len().alias("n_seeds"),
        ])
        .sort([
            "cohort_type", "ranking_mode", "sasrec_score_state_source",
            "variant", "top_M",
        ])
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
