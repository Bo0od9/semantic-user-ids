"""Statistics for the SASRec-score CatBoost reranker."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.stats.paired import paired_family_report  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


SEEDS = (42, 43, 44)
PRIMARY_M = 1000

COHORT_TYPE = "diagnostic_1500"
RANKING_MODE = "catboost_rerank"
EVAL_PROTOCOL = "P3_diagnostic_catboost_rerank"
EVAL_USER_SELECTION = "fixed_diagnostic_cohort"
EVAL_USERS = 1500


def _load_per_user_at10(run_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = REPO_ROOT / "saved" / run_name / "per_user_at10.npz"
    if not path.exists():
        return None
    arr = np.load(path)
    return arr["user_ids"].astype(np.int64), arr["ndcg"].astype(np.float64)


def _assert_diagnostic_cohort(run_name: str) -> None:
    """Guard against accidentally pulling the 8428-user full_test cohort."""
    if "__full_seed" in run_name:
        raise AssertionError(
            f"refusing to use full_test cohort run in diagnostic stats: {run_name}"
        )


def _aligned_means(template_a: str, template_b: str, M: int) -> tuple[np.ndarray, np.ndarray, list[float]] | None:
    per_seed_a: list[dict[int, float]] = []
    per_seed_b: list[dict[int, float]] = []
    for seed in SEEDS:
        run_a = template_a.format(M=M, seed=seed)
        run_b = template_b.format(M=M, seed=seed)
        _assert_diagnostic_cohort(run_a)
        _assert_diagnostic_cohort(run_b)
        a = _load_per_user_at10(run_a)
        b = _load_per_user_at10(run_b)
        if a is None or b is None:
            return None
        per_seed_a.append({int(u): float(v) for u, v in zip(a[0].tolist(), a[1].tolist())})
        per_seed_b.append({int(u): float(v) for u, v in zip(b[0].tolist(), b[1].tolist())})
    common = set(per_seed_a[0].keys())
    for d in per_seed_a[1:] + per_seed_b:
        common &= set(d.keys())
    common_uids = sorted(common)
    a_per_seed = np.stack([np.array([d[int(u)] for u in common_uids]) for d in per_seed_a])
    b_per_seed = np.stack([np.array([d[int(u)] for u in common_uids]) for d in per_seed_b])
    a_mean = a_per_seed.mean(axis=0)
    b_mean = b_per_seed.mean(axis=0)
    per_seed_diffs = [(a_per_seed[s] - b_per_seed[s]).mean() for s in range(len(SEEDS))]
    return a_mean, b_mean, per_seed_diffs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--state-source",
        choices=["split_aware", "legacy_first_available"],
        default="split_aware",
        help=(
            "Which set of runs to compare. ``split_aware`` (Part-7 fix) uses "
            "the ``__splitaware`` run-name suffix produced by "
            "``train_sasrec_compat_reranker.py --sasrec-score-state-source "
            "split_aware``. ``legacy_first_available`` reproduces the pre-fix "
            "first-wins collapse runs (no suffix)."
        ),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output CSV path. Default: "
            "``results/stats_sasrec_compat_reranker_<state_source>.csv``."
        ),
    )
    args = p.parse_args()

    state_tag = "__splitaware" if args.state_source == "split_aware" else ""
    out_path = args.out or (
        REPO_ROOT / "results" / f"stats_sasrec_compat_reranker_{args.state_source}.csv"
    )

    def _tpl(variant: str) -> str:
        return (
            f"sasrec_compat_reranker__variant_{variant}__M{{M}}{state_tag}"
            f"_seed{{seed}}"
        )

    treatment_pat = _tpl("sasrec_compat_real")
    contrasts = [
        ("D1_1_vs_stats_only", _tpl("stats_only"), 0.005, 1500),
        ("D1_2_vs_sasrec_only_catboost", _tpl("sasrec_score_only_catboost"), 0.005, 1500),
        ("D1_3_vs_compat_permuted_user", _tpl("sasrec_compat_permuted_user"), 0.005, 1500),
        ("D1_4_vs_random_hash_item", _tpl("sasrec_compat_random_hash_item"), 0.003, 1500),
    ]

    rows: list[dict] = []
    triples_primary: list[tuple[str, np.ndarray, np.ndarray]] = []
    deltas_metadata: list[dict] = []
    for cname, baseline_pat, delta_thresh, n_min in contrasts:
        out = _aligned_means(treatment_pat, baseline_pat, PRIMARY_M)
        if out is None:
            logger.warning("skip %s: missing per_user_at10 files", cname)
            continue
        a_mean, b_mean, per_seed = out
        triples_primary.append((cname, a_mean, b_mean))
        delta = float((a_mean - b_mean).mean())
        sign_consistent = all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)
        deltas_metadata.append({
            "name": cname,
            "M": PRIMARY_M,
            "n_paired": int(len(a_mean)),
            "delta_threshold": float(delta_thresh),
            "n_min": int(n_min),
            "mean_delta": delta,
            "sign_consistent_3_of_3": bool(sign_consistent),
            "per_seed_deltas": per_seed,
        })

    if triples_primary:
        family = paired_family_report(
            triples_primary, alpha=0.05, correction="holm", n_bootstrap=10000, seed=0,
            alternative="two-sided",
        )
        family_pl = pl.from_pandas(family)
        meta_pl = pl.DataFrame([{k: v for k, v in d.items() if k != "per_seed_deltas"} for d in deltas_metadata])
        merged = family_pl.join(meta_pl, on="name", how="left")
        merged = merged.with_columns(
            pl.when(
                (pl.col("mean_delta") >= pl.col("delta_threshold"))
                & (pl.col("p_adj") < 0.05)
                & (pl.col("sign_consistent_3_of_3"))
                & (pl.col("n_paired") >= pl.col("n_min"))
            ).then(pl.lit("PASS"))
            .otherwise(pl.lit("NEGATIVE"))
            .alias("decision")
        )
        merged = merged.with_columns([
            pl.lit(COHORT_TYPE).alias("cohort_type"),
            pl.lit(RANKING_MODE).alias("ranking_mode"),
            pl.lit(EVAL_PROTOCOL).alias("eval_protocol"),
            pl.lit(EVAL_USER_SELECTION).alias("eval_user_selection"),
            pl.lit(str(EVAL_USERS)).alias("eval_users"),
            pl.lit("n/a").alias("seen_policy"),
            pl.lit("topM_SASRec_see_run_name").alias("candidate_M"),
            pl.lit("mixed_see_substrate").alias("code_budget_type"),
            pl.lit("true").alias("uses_sasrec_score"),
            pl.lit(args.state_source).alias("sasrec_score_state_source"),
        ])
        for d in deltas_metadata:
            rows.append({
                "name": d["name"],
                "M": d["M"],
                "n_paired": d["n_paired"],
                "mean_delta": d["mean_delta"],
                "per_seed_d_42": d["per_seed_deltas"][0],
                "per_seed_d_43": d["per_seed_deltas"][1],
                "per_seed_d_44": d["per_seed_deltas"][2],
                "delta_threshold": d["delta_threshold"],
                "sign_consistent_3_of_3": d["sign_consistent_3_of_3"],
            })
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.write_csv(out_path)
        print(merged)
        print()
        print(f"State source: {args.state_source}")
        print("Per-seed deltas:")
        for d in deltas_metadata:
            print(f"  {d['name']}: per_seed=[{d['per_seed_deltas'][0]:+.5f}, {d['per_seed_deltas'][1]:+.5f}, {d['per_seed_deltas'][2]:+.5f}]")
        logger.info("wrote %s (%d rows)", out_path.relative_to(REPO_ROOT), merged.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
