"""Statistics for the hard-negative CatBoost reranker (excl-all-positives re-test)."""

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

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


SEEDS = (42, 43, 44)
LOSSES = ("YetiRank", "PairLogit")

COHORT_TYPE = "diagnostic_1500"
RANKING_MODE = "listwise_catboost_rerank"
EVAL_PROTOCOL = "P_HN_diagnostic_listwise"
EVAL_USER_SELECTION = "fixed_diagnostic_cohort"
EVAL_USERS = 1500
SPRINT_ID = "sprint_hard_negative_catboost_excl_all_pos"
FAMILY_SIZE_LOCAL = 8


def _load_per_user_at10(run_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = REPO_ROOT / "saved" / run_name / "per_user_at10.npz"
    if not path.exists():
        return None
    arr = np.load(path)
    return arr["user_ids"].astype(np.int64), arr["ndcg"].astype(np.float64)


def _assert_diagnostic_cohort(run_name: str) -> None:
    if "__full_seed" in run_name or "__full" in run_name.split("_seed")[0]:
        raise AssertionError(
            "refusing to use full_test cohort run in diagnostic stats: "
            f"{run_name}"
        )


def _aligned_means(
    template_a: str,
    template_b: str,
) -> tuple[np.ndarray, np.ndarray, list[float]] | None:
    per_seed_a: list[dict[int, float]] = []
    per_seed_b: list[dict[int, float]] = []
    for seed in SEEDS:
        run_a = template_a.format(seed=seed)
        run_b = template_b.format(seed=seed)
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
    if not common_uids:
        return None
    a_per_seed = np.stack([np.array([d[u] for u in common_uids]) for d in per_seed_a])
    b_per_seed = np.stack([np.array([d[u] for u in common_uids]) for d in per_seed_b])
    a_mean = a_per_seed.mean(axis=0)
    b_mean = b_per_seed.mean(axis=0)
    per_seed_diffs = [(a_per_seed[s] - b_per_seed[s]).mean() for s in range(len(SEEDS))]
    return a_mean, b_mean, per_seed_diffs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "stats_hard_negative_catboost_excl_all_pos.csv",
    )
    args = p.parse_args()

    contrasts: list[tuple[str, str, str, float, int]] = []
    contrast_specs: list[tuple[str, str, str, float, int]] = [
        ("HN1_excl", "sasrec_stats_semantic_real", "sasrec_stats", 0.003, 1000),
        ("HN2_excl", "sasrec_stats_semantic_real", "sasrec_stats_semantic_permuted", 0.003, 1000),
        ("HN3_excl", "sasrec_stats_semantic_real", "baseline_sasrec_order", 0.000, 1000),
        ("HN4_excl", "sasrec_stats", "sasrec_only", 0.001, 1000),
    ]
    for hn_id, treatment_preset, control_preset, thr, n_min in contrast_specs:
        for loss in LOSSES:
            name = f"{hn_id}_{loss}"
            t_tmpl = f"hardneg_{loss}_{treatment_preset}_excl_all_pos_seed{{seed}}"
            if control_preset == "baseline_sasrec_order":
                c_tmpl = "hardneg_baseline_sasrec_order_seed{seed}"
            else:
                c_tmpl = f"hardneg_{loss}_{control_preset}_excl_all_pos_seed{{seed}}"
            contrasts.append((name, t_tmpl, c_tmpl, thr, n_min))

    rows: list[dict] = []
    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    deltas_metadata: list[dict] = []
    for cname, t_tmpl, c_tmpl, thr, n_min in contrasts:
        out = _aligned_means(t_tmpl, c_tmpl)
        if out is None:
            logger.warning("skip %s: missing per_user_at10 files (%s, %s)", cname, t_tmpl, c_tmpl)
            continue
        a_mean, b_mean, per_seed = out
        triples.append((cname, a_mean, b_mean))
        delta = float((a_mean - b_mean).mean())
        sign_consistent = all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)
        deltas_metadata.append({
            "name": cname,
            "loss_function": cname.split("_")[-1],
            "hypothesis_id": cname.rsplit("_", 1)[0],
            "n_paired": int(len(a_mean)),
            "delta_threshold": float(thr),
            "n_min": int(n_min),
            "mean_delta": delta,
            "sign_consistent_3_of_3": bool(sign_consistent),
            "per_seed_deltas": per_seed,
        })

    if not triples:
        logger.error("no contrasts produced — nothing to write to %s", args.out)
        return 1

    family = paired_family_report(
        triples,
        alpha=0.05,
        correction="holm",
        n_bootstrap=10000,
        seed=0,
        alternative="greater",
    )
    family_pl = pl.from_pandas(family)
    meta_pl = pl.DataFrame(
        [{k: v for k, v in d.items() if k != "per_seed_deltas"} for d in deltas_metadata]
    )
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
        pl.lit(SPRINT_ID).alias("sprint_id"),
        pl.lit(FAMILY_SIZE_LOCAL).alias("family_size_local"),
        pl.lit(COHORT_TYPE).alias("cohort_type"),
        pl.lit(RANKING_MODE).alias("ranking_mode"),
        pl.lit(EVAL_PROTOCOL).alias("eval_protocol"),
        pl.lit(EVAL_USER_SELECTION).alias("eval_user_selection"),
        pl.lit(str(EVAL_USERS)).alias("eval_users"),
        pl.lit("n/a").alias("seen_policy"),
        pl.lit("topM_SASRec_see_run_name").alias("candidate_M"),
        pl.lit("mixed_see_substrate").alias("code_budget_type"),
        pl.lit("true").alias("uses_sasrec_score"),
        pl.lit("split_aware").alias("sasrec_score_state_source"),
    ])
    for d in deltas_metadata:
        rows.append({
            "name": d["name"],
            "hypothesis_id": d["hypothesis_id"],
            "loss_function": d["loss_function"],
            "n_paired": d["n_paired"],
            "mean_delta": d["mean_delta"],
            "per_seed_d_42": d["per_seed_deltas"][0],
            "per_seed_d_43": d["per_seed_deltas"][1],
            "per_seed_d_44": d["per_seed_deltas"][2],
            "delta_threshold": d["delta_threshold"],
            "sign_consistent_3_of_3": d["sign_consistent_3_of_3"],
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.write_csv(args.out)
    print(merged)
    print()
    print(f"Sprint: {SPRINT_ID} | Local Holm family size = {FAMILY_SIZE_LOCAL}")
    print("Per-seed deltas:")
    for d in deltas_metadata:
        ps = d["per_seed_deltas"]
        print(
            f"  {d['name']}: per_seed=[{ps[0]:+.5f}, {ps[1]:+.5f}, {ps[2]:+.5f}] "
            f"threshold={d['delta_threshold']:+.4f}"
        )
    logger.info("wrote %s (%d rows)", args.out.relative_to(REPO_ROOT), merged.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
