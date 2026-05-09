"""Statistics for the revalidated score ensemble."""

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
SAVED_DIR = REPO_ROOT / "saved" / "score_ensemble"
RESULTS_DIR = REPO_ROOT / "results"

SPRINT_ID = "sprint_revalidated_score_ensemble"
COHORT_TYPE = "full_8428"
RANKING_MODE = "score_level_ensemble"
EVAL_PROTOCOL = "P_SE_full_score_ensemble"
EVAL_USERS = 8428
PRIMARY_FAMILY_SIZE = 9
CANDIDATE_M = 2000
T_GATE_PRIMARY = 0

VARIANTS = ("hsk_prefix2_distinct", "hsk_prefix3_distinct", "hsk_adaptive_prefix")
CODE_VARIANTS = ("real", "permuted_uidstable", "random_hash_user")
CONTRAST_SHORT_NAMES = {
    "hsk_prefix2_distinct": "prefix2",
    "hsk_prefix3_distinct": "prefix3",
    "hsk_adaptive_prefix": "adaptive",
}


def _suffix_for(code_variant: str) -> str:
    return "" if code_variant == "real" else f"_{code_variant}"


def _load_per_user(seed: int, code_variant: str) -> pl.DataFrame | None:
    path = SAVED_DIR / f"seed{seed}{_suffix_for(code_variant)}" / "per_user.parquet"
    if not path.exists():
        return None
    return pl.read_parquet(path).with_columns(
        pl.lit(seed).alias("seed"),
        pl.lit(code_variant).alias("code_variant"),
    )


def _gather_all() -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for seed in SEEDS:
        for cv in CODE_VARIANTS:
            df = _load_per_user(seed, cv)
            if df is None:
                logger.warning(
                    "missing per_user.parquet: seed=%d code_variant=%s", seed, cv
                )
                continue
            frames.append(df)
    if not frames:
        raise RuntimeError("no per_user.parquet found under saved/score_ensemble/")
    return pl.concat(frames, how="diagonal")


def _best_lambda(summary: pl.DataFrame, code_variant: str, variant: str) -> float | None:
    """Return val-best λ on NDCG@10 for the given arm, or ``None`` if the arm"""
    sub = summary.filter(
        (pl.col("split") == "val")
        & (pl.col("T_gate") == T_GATE_PRIMARY)
        & (pl.col("code_variant") == code_variant)
        & (pl.col("variant") == variant)
    ).sort("ndcg@10_mean", descending=True)
    if sub.height == 0:
        return None
    return float(sub.head(1)["lambda"][0])


def _per_user_mean_across_seeds(
    pu: pl.DataFrame,
    code_variant: str,
    variant: str,
    lam: float,
    metric: str = "ndcg@10",
    split: str = "test",
) -> dict[int, float] | None:
    """Return per-uid mean of ``metric`` across seeds for the given cell."""
    rows = pu.filter(
        (pl.col("code_variant") == code_variant)
        & (pl.col("variant") == variant)
        & ((pl.col("lambda") - lam).abs() < 1e-9)
        & (pl.col("split") == split)
        & (pl.col("T_gate") == T_GATE_PRIMARY)
    )
    if rows.height == 0:
        return None
    means = rows.group_by("uid").agg(pl.col(metric).mean().alias("metric"))
    return {int(u): float(m) for u, m in zip(means["uid"], means["metric"])}


def _per_seed_means_dict(
    pu: pl.DataFrame,
    code_variant: str,
    variant: str,
    lam: float,
    metric: str = "ndcg@10",
    split: str = "test",
) -> list[dict[int, float]]:
    out: list[dict[int, float]] = []
    for seed in SEEDS:
        rows = pu.filter(
            (pl.col("seed") == seed)
            & (pl.col("code_variant") == code_variant)
            & (pl.col("variant") == variant)
            & ((pl.col("lambda") - lam).abs() < 1e-9)
            & (pl.col("split") == split)
            & (pl.col("T_gate") == T_GATE_PRIMARY)
        )
        if rows.height == 0:
            return []
        d = {int(u): float(v) for u, v in zip(rows["uid"], rows[metric])}
        out.append(d)
    return out


def _align(
    a_map: dict[int, float], b_map: dict[int, float]
) -> tuple[np.ndarray, np.ndarray]:
    common = sorted(set(a_map) & set(b_map))
    a = np.array([a_map[u] for u in common], dtype=np.float64)
    b = np.array([b_map[u] for u in common], dtype=np.float64)
    return a, b


def _per_seed_deltas(
    pu: pl.DataFrame,
    cv_a: str,
    cv_b: str,
    variant: str,
    lam_a: float,
    lam_b: float,
) -> list[float]:
    """Per-seed mean delta (used to check sign-consistency 3/3)."""
    a_seeds = _per_seed_means_dict(pu, cv_a, variant, lam_a)
    b_seeds = _per_seed_means_dict(pu, cv_b, variant, lam_b)
    if not a_seeds or not b_seeds:
        return []
    per_seed: list[float] = []
    for sa, sb in zip(a_seeds, b_seeds, strict=True):
        common = sorted(set(sa) & set(sb))
        if not common:
            return []
        diffs = np.array([sa[u] - sb[u] for u in common], dtype=np.float64)
        per_seed.append(float(diffs.mean()))
    return per_seed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR / "stats_score_ensemble_revalidated.csv",
    )
    p.add_argument("--n-bootstrap", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--delta-threshold", type=float, default=0.003)
    p.add_argument("--n-min", type=int, default=1000)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    summary_path = RESULTS_DIR / "score_ensemble_summary.csv"
    assert summary_path.exists(), (
        f"missing {summary_path} — run scripts/aggregate_score_ensemble.py first"
    )
    summary = pl.read_csv(summary_path)
    pu = _gather_all()

    lambdas: dict[tuple[str, str], float | None] = {}
    for variant in VARIANTS:
        for cv in CODE_VARIANTS:
            lam = _best_lambda(summary, cv, variant)
            lambdas[(cv, variant)] = lam
            if lam is None:
                logger.warning(
                    "λ_best %s / %s = MISSING (arm not in summary CSV — "
                    "contrasts will be marked DEFERRED)", cv, variant
                )
            else:
                logger.info("λ_best %s / %s = %g", cv, variant, lam)

    primary_triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    primary_meta: list[dict] = []
    deferred_primary: list[dict] = []

    contrast_specs_primary = [
        ("vs_baseline", "real", "real", lambda v: 0.0),
        (
            "vs_permuted",
            "real",
            "permuted_uidstable",
            lambda v: lambdas[("permuted_uidstable", v)],
        ),
        (
            "vs_random_hash",
            "real",
            "random_hash_user",
            lambda v: lambdas[("random_hash_user", v)],
        ),
    ]

    for variant in VARIANTS:
        short = CONTRAST_SHORT_NAMES[variant]
        lam_a = lambdas[("real", variant)]
        if lam_a is None:
            logger.warning("real arm missing for %s — skipping all contrasts", variant)
            continue
        for contrast, cv_a, cv_b, lam_b_for in contrast_specs_primary:
            lam_b = lam_b_for(variant)
            name = f"SE_{short}_{contrast}"
            if lam_b is None:
                deferred_primary.append({
                    "name": name,
                    "hypothesis_id": name,
                    "variant": variant,
                    "contrast": contrast,
                    "code_variant_a": cv_a,
                    "code_variant_b": cv_b,
                    "lambda_a": float(lam_a),
                    "lambda_b": float("nan"),
                    "T_gate": int(T_GATE_PRIMARY),
                    "metric": "ndcg@10",
                    "n_paired": 0,
                    "mean_delta": float("nan"),
                    "median_delta": float("nan"),
                    "frac_improved": float("nan"),
                    "ci_lo": float("nan"),
                    "ci_hi": float("nan"),
                    "cohens_dz": float("nan"),
                    "p_raw": float("nan"),
                    "p_adj": float("nan"),
                    "reject": False,
                    "delta_threshold": float(args.delta_threshold),
                    "n_min": int(args.n_min),
                    "sign_consistent_3_of_3": False,
                    "per_seed_d_42": float("nan"),
                    "per_seed_d_43": float("nan"),
                    "per_seed_d_44": float("nan"),
                    "family": "primary_per_arm",
                    "family_size_local": PRIMARY_FAMILY_SIZE,
                    "decision": "DEFERRED_AWAITING_RUN",
                    "n_family": 0,
                })
                continue
            a_map = _per_user_mean_across_seeds(pu, cv_a, variant, lam_a)
            b_map = _per_user_mean_across_seeds(pu, cv_b, variant, lam_b)
            if a_map is None or b_map is None:
                deferred_primary.append({
                    "name": name,
                    "hypothesis_id": name,
                    "variant": variant,
                    "contrast": contrast,
                    "code_variant_a": cv_a,
                    "code_variant_b": cv_b,
                    "lambda_a": float(lam_a),
                    "lambda_b": float(lam_b),
                    "T_gate": int(T_GATE_PRIMARY),
                    "metric": "ndcg@10",
                    "n_paired": 0,
                    "mean_delta": float("nan"),
                    "median_delta": float("nan"),
                    "frac_improved": float("nan"),
                    "ci_lo": float("nan"),
                    "ci_hi": float("nan"),
                    "cohens_dz": float("nan"),
                    "p_raw": float("nan"),
                    "p_adj": float("nan"),
                    "reject": False,
                    "delta_threshold": float(args.delta_threshold),
                    "n_min": int(args.n_min),
                    "sign_consistent_3_of_3": False,
                    "per_seed_d_42": float("nan"),
                    "per_seed_d_43": float("nan"),
                    "per_seed_d_44": float("nan"),
                    "family": "primary_per_arm",
                    "family_size_local": PRIMARY_FAMILY_SIZE,
                    "decision": "DEFERRED_AWAITING_RUN",
                    "n_family": 0,
                })
                continue
            a, b = _align(a_map, b_map)
            primary_triples.append((name, a, b))
            per_seed = _per_seed_deltas(pu, cv_a, cv_b, variant, lam_a, lam_b)
            sign_consistent = (
                bool(per_seed) and (all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed))
            )
            primary_meta.append({
                "name": name,
                "hypothesis_id": name,
                "variant": variant,
                "contrast": contrast,
                "code_variant_a": cv_a,
                "code_variant_b": cv_b,
                "lambda_a": float(lam_a),
                "lambda_b": float(lam_b),
                "T_gate": int(T_GATE_PRIMARY),
                "metric": "ndcg@10",
                "n_paired": int(a.shape[0]),
                "delta_threshold": float(args.delta_threshold),
                "n_min": int(args.n_min),
                "sign_consistent_3_of_3": bool(sign_consistent),
                "per_seed_d_42": per_seed[0] if len(per_seed) > 0 else float("nan"),
                "per_seed_d_43": per_seed[1] if len(per_seed) > 1 else float("nan"),
                "per_seed_d_44": per_seed[2] if len(per_seed) > 2 else float("nan"),
                "family": "primary_per_arm",
                "family_size_local": PRIMARY_FAMILY_SIZE,
            })

    if primary_triples:
        family = paired_family_report(
            primary_triples,
            alpha=args.alpha,
            correction="holm",
            n_bootstrap=args.n_bootstrap,
            seed=args.bootstrap_seed,
            alternative="greater",
        )
        family_pl = pl.from_pandas(family)
        meta_pl = pl.DataFrame(primary_meta)
        primary = family_pl.join(meta_pl, on="name", how="left").rename({"n": "n_family"})
        primary = primary.with_columns(
            pl.when(
                (pl.col("mean_delta") >= pl.col("delta_threshold"))
                & (pl.col("p_adj") < args.alpha)
                & (pl.col("sign_consistent_3_of_3"))
                & (pl.col("n_paired") >= pl.col("n_min"))
            ).then(pl.lit("PASS"))
            .otherwise(pl.lit("NEGATIVE"))
            .alias("decision"),
        )
    else:
        primary = None
        logger.warning(
            "no primary triples built — all arms missing? CSV will contain "
            "DEFERRED rows only."
        )

    deferred_primary_df = (
        pl.DataFrame(deferred_primary) if deferred_primary else None
    )

    secondary_rows: list[dict] = []
    deferred_secondary: list[dict] = []

    contrast_specs_secondary = [
        ("vs_permuted_sharedλ", "real", "permuted_uidstable"),
        ("vs_random_hash_sharedλ", "real", "random_hash_user"),
    ]
    for variant in VARIANTS:
        short = CONTRAST_SHORT_NAMES[variant]
        lam_a = lambdas[("real", variant)]
        if lam_a is None:
            continue
        lam_b = lam_a
        for contrast, cv_a, cv_b in contrast_specs_secondary:
            name = f"SE_{short}_{contrast}"
            a_map = _per_user_mean_across_seeds(pu, cv_a, variant, lam_a)
            b_map = _per_user_mean_across_seeds(pu, cv_b, variant, lam_b)
            if a_map is None or b_map is None:
                deferred_secondary.append({
                    "name": name,
                    "hypothesis_id": name,
                    "variant": variant,
                    "contrast": contrast,
                    "code_variant_a": cv_a,
                    "code_variant_b": cv_b,
                    "lambda_a": float(lam_a),
                    "lambda_b": float(lam_b),
                    "T_gate": int(T_GATE_PRIMARY),
                    "metric": "ndcg@10",
                    "n_paired": 0,
                    "mean_delta": float("nan"),
                    "median_delta": float("nan"),
                    "frac_improved": float("nan"),
                    "ci_lo": float("nan"),
                    "ci_hi": float("nan"),
                    "cohens_dz": float("nan"),
                    "p_raw": float("nan"),
                    "p_adj": float("nan"),
                    "reject": False,
                    "delta_threshold": float("nan"),
                    "n_min": 0,
                    "sign_consistent_3_of_3": False,
                    "per_seed_d_42": float("nan"),
                    "per_seed_d_43": float("nan"),
                    "per_seed_d_44": float("nan"),
                    "family": "secondary_shared_lambda",
                    "family_size_local": 0,
                    "decision": "DEFERRED_AWAITING_RUN",
                    "n_family": 0,
                })
                continue
            a, b = _align(a_map, b_map)
            diff = a - b
            mean_delta = float(diff.mean()) if a.size else 0.0
            median_delta = float(np.median(diff)) if a.size else 0.0
            frac_improved = float((diff > 0).mean()) if a.size else 0.0
            per_seed = _per_seed_deltas(pu, cv_a, cv_b, variant, lam_a, lam_b)
            sign_consistent = (
                bool(per_seed) and (all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed))
            )
            secondary_rows.append({
                "name": name,
                "hypothesis_id": name,
                "variant": variant,
                "contrast": contrast,
                "code_variant_a": cv_a,
                "code_variant_b": cv_b,
                "lambda_a": float(lam_a),
                "lambda_b": float(lam_b),
                "T_gate": int(T_GATE_PRIMARY),
                "metric": "ndcg@10",
                "n_paired": int(a.shape[0]),
                "mean_delta": mean_delta,
                "median_delta": median_delta,
                "frac_improved": frac_improved,
                "ci_lo": float("nan"),
                "ci_hi": float("nan"),
                "cohens_dz": float("nan"),
                "p_raw": float("nan"),
                "p_adj": float("nan"),
                "reject": False,
                "delta_threshold": float("nan"),
                "n_min": 0,
                "sign_consistent_3_of_3": bool(sign_consistent),
                "per_seed_d_42": per_seed[0] if len(per_seed) > 0 else float("nan"),
                "per_seed_d_43": per_seed[1] if len(per_seed) > 1 else float("nan"),
                "per_seed_d_44": per_seed[2] if len(per_seed) > 2 else float("nan"),
                "family": "secondary_shared_lambda",
                "family_size_local": 0,
                "decision": "DESCRIPTIVE",
                "n_family": int(a.shape[0]),
            })

    secondary_df = (
        pl.DataFrame(secondary_rows) if secondary_rows else None
    )
    deferred_secondary_df = (
        pl.DataFrame(deferred_secondary) if deferred_secondary else None
    )

    common_const_exprs = [
        pl.lit(SPRINT_ID).alias("sprint_id"),
        pl.lit(COHORT_TYPE).alias("cohort_type"),
        pl.lit(RANKING_MODE).alias("ranking_mode"),
        pl.lit(EVAL_PROTOCOL).alias("eval_protocol"),
        pl.lit(str(EVAL_USERS)).alias("eval_users"),
        pl.lit("n/a").alias("seen_policy"),
        pl.lit(str(CANDIDATE_M)).alias("candidate_M"),
        pl.lit("true").alias("uses_sasrec_score"),
    ]
    frames: list[pl.DataFrame] = []
    for df in (primary, deferred_primary_df, secondary_df, deferred_secondary_df):
        if df is None:
            continue
        frames.append(df.with_columns(common_const_exprs))
    if not frames:
        raise RuntimeError(
            "stats_score_ensemble_revalidated.py produced no rows — "
            "expected at least one (variant × contrast) cell to materialise."
        )
    merged = pl.concat(frames, how="diagonal")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.write_csv(args.out)
    logger.info("wrote %s (%d rows)", args.out.relative_to(REPO_ROOT), merged.height)
    logger.info(
        "  primary triples: %d / %d (rest DEFERRED_AWAITING_RUN); secondary rows: %d / 6 (rest DEFERRED)",
        len(primary_triples),
        PRIMARY_FAMILY_SIZE,
        len(secondary_rows),
    )

    print(merged)
    print()
    print(
        f"Sprint: {SPRINT_ID} | Local Holm family size = {PRIMARY_FAMILY_SIZE}"
    )
    print("Per-seed deltas (primary family):")
    for d in primary_meta:
        ps = [d["per_seed_d_42"], d["per_seed_d_43"], d["per_seed_d_44"]]
        ps_str = ", ".join(f"{x:+.5f}" for x in ps)
        print(
            f"  {d['name']:36s} per_seed=[{ps_str}] threshold={d['delta_threshold']:+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
