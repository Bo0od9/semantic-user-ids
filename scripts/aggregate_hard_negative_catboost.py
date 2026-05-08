"""Aggregate Hard-Negative CatBoost reranker metrics across seeds."""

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


def _derive_cohort_type(cohort: str) -> str:
    if cohort == "full_test":
        return "full_test"
    if cohort == "1500_diagnostic":
        return "diagnostic_1500"
    return f"unknown_{cohort}"


def _derive_ranking_mode(variant: str) -> str:
    if variant == "baseline_sasrec_order":
        return "original_sasrec_order"
    return "listwise_catboost_rerank"


def _derive_eval_protocol(cohort_type: str, ranking_mode: str) -> str:
    if cohort_type == "full_test" and ranking_mode == "original_sasrec_order":
        return "P_HN_full_sasrec_baseline"
    if cohort_type == "diagnostic_1500" and ranking_mode == "original_sasrec_order":
        return "P_HN_diagnostic_sasrec_baseline"
    if cohort_type == "diagnostic_1500" and ranking_mode == "listwise_catboost_rerank":
        return "P_HN_diagnostic_listwise"
    return f"unknown_{cohort_type}_{ranking_mode}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        "--out-csv",
        dest="out",
        type=Path,
        default=REPO_ROOT / "results" / "hard_negative_catboost.csv",
        help=(
            "Output CSV path. Default = frozen legacy results path; "
            "use a distinct path (e.g. hard_negative_catboost_excl_all_pos.csv) "
            "for the Стадия-4 excl_all_pos re-test sprint."
        ),
    )
    p.add_argument(
        "--runs-glob",
        type=str,
        default="hardneg_*",
        help=(
            "Glob (relative to saved/) selecting run directories to "
            "aggregate. Default matches all hardneg_* runs. Use "
            "'hardneg_*_excl_all_pos_seed*' to isolate the excl_all_pos "
            "re-test family without mixing it into the legacy CSV."
        ),
    )
    p.add_argument(
        "--include-baseline-glob",
        type=str,
        default=None,
        help=(
            "Optional secondary glob (relative to saved/) folded into the "
            "scan — typically used to reuse legacy baseline runs "
            "('hardneg_baseline_sasrec_order_seed*') alongside a focused "
            "primary --runs-glob."
        ),
    )
    args = p.parse_args()

    run_dirs = list((REPO_ROOT / "saved").glob(args.runs_glob))
    if args.include_baseline_glob:
        run_dirs.extend((REPO_ROOT / "saved").glob(args.include_baseline_glob))
    rows: list[dict] = []
    for run_dir in sorted(set(run_dirs)):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        with metrics_path.open() as fh:
            m = json.load(fh)
        run_name = m.get("run_name", run_dir.name)
        variant = m.get("variant", "?")
        loss_function = m.get("loss_function")
        preset_id = m.get("preset_id")
        cohort = m.get("cohort", "?")
        try:
            seed = int(run_dir.name.split("_seed")[-1])
        except Exception:
            continue
        top_M = int(m.get("top_M", 0))
        cr_dict = m["metrics"].get("candidate_recall", {})
        candidate_recall_at_M = cr_dict.get(str(top_M))
        if candidate_recall_at_M is None:
            candidate_recall_at_M = cr_dict.get(top_M)
        cohort_type = _derive_cohort_type(cohort)
        ranking_mode = _derive_ranking_mode(variant)
        eval_protocol = _derive_eval_protocol(cohort_type, ranking_mode)
        n_eval_users = int(m.get("n_eval_users", 0))
        uses_sasrec_score = (
            "true" if ranking_mode == "listwise_catboost_rerank" else "n/a_baseline"
        )
        rows.append({
            "run_name": run_name,
            "variant": variant,
            "loss_function": loss_function,
            "preset_id": preset_id,
            "preset_name": m.get("preset_name"),
            "compat_control": m.get("compat_control"),
            "top_M": top_M,
            "group_size": m.get("group_size"),
            "cohort": cohort,
            "cohort_type": cohort_type,
            "ranking_mode": ranking_mode,
            "eval_protocol": eval_protocol,
            "uses_sasrec_score": uses_sasrec_score,
            "exclude_all_user_positives": bool(
                m.get("exclude_all_user_positives", False)
            ),
            "code_budget_type": (
                "mixed_see_substrate"
                if ranking_mode == "listwise_catboost_rerank"
                else "n/a_baseline_no_codes"
            ),
            "seed": seed,
            "n_eval_users": n_eval_users,
            "ndcg_at_10": m["metrics"]["ndcg"]["10"],
            "ndcg_at_100": m["metrics"]["ndcg"]["100"],
            "recall_at_10": m["metrics"]["recall"]["10"],
            "recall_at_100": m["metrics"]["recall"]["100"],
            "hitrate_at_10": m["metrics"]["hitrate"]["10"],
            "coverage_at_10": m["metrics"]["coverage"].get("10"),
            "candidate_recall_at_M": candidate_recall_at_M,
            "best_iteration": m.get("best_iteration"),
        })

    if not rows:
        logger.error(
            "no runs matched glob %r (or --include-baseline-glob) under %s; "
            "expected saved/<glob>/metrics.json",
            args.runs_glob, REPO_ROOT / "saved",
        )
        return 1
    df = pl.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.out)
    logger.info(
        "wrote %s (%d rows)",
        args.out.relative_to(REPO_ROOT),
        df.height,
    )

    summary = (
        df.group_by(["loss_function", "preset_id", "cohort_type", "ranking_mode"])
        .agg([
            pl.col("ndcg_at_10").mean().alias("ndcg_at_10_mean"),
            pl.col("ndcg_at_10").std(ddof=1).alias("ndcg_at_10_std"),
            pl.col("recall_at_10").mean().alias("recall_at_10_mean"),
            pl.col("coverage_at_10").mean().alias("coverage_at_10_mean"),
            pl.col("candidate_recall_at_M").mean().alias("candrec_mean"),
            pl.col("seed").len().alias("n_seeds"),
            pl.col("n_eval_users").max().alias("n_eval_users"),
        ])
        .sort(["loss_function", "preset_id"], nulls_last=True)
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
