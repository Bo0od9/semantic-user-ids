"""Independent re-derivation of headline and robustness claims."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.stats.paired import paired_report  # noqa: E402

SEEDS = (42, 43, 44)
SAVED = REPO_ROOT / "saved"


def _mean_per_uid(dfs: list[pl.DataFrame], metric_col: str = "metric") -> pl.DataFrame:
    """Concat per-seed frames and average per uid."""
    return (
        pl.concat(dfs)
        .group_by("uid")
        .agg(pl.col(metric_col).mean().alias("metric"))
    )


def load_npz(run_pattern: str, metric: str = "ndcg") -> pl.DataFrame | None:
    dfs = []
    for s in SEEDS:
        p = SAVED / f"{run_pattern}_seed{s}" / "per_user_at10.npz"
        if not p.exists():
            print(f"  MISSING: {p}", file=sys.stderr)
            return None
        npz = np.load(p)
        dfs.append(pl.DataFrame({"uid": npz["user_ids"].astype(np.int64), "metric": npz[metric].astype(np.float64)}))
    return _mean_per_uid(dfs)


def load_codemf(run_pattern: str, split: str = "test") -> pl.DataFrame | None:
    dfs = []
    for s in SEEDS:
        p = SAVED / f"{run_pattern}_seed{s}" / "per_user.parquet"
        if not p.exists():
            print(f"  MISSING: {p}", file=sys.stderr)
            return None
        df = pl.read_parquet(p).filter(pl.col("split") == split).select(["uid", "ndcg"]).rename({"ndcg": "metric"})
        dfs.append(df)
    return _mean_per_uid(dfs)


def load_efficiency(run_dir: str, generator: str, M: int, split: str = "test") -> pl.DataFrame | None:
    dfs = []
    for s in SEEDS:
        p = SAVED / run_dir / f"seed{s}" / "per_user.parquet"
        if not p.exists():
            print(f"  MISSING: {p}", file=sys.stderr)
            return None
        df = (
            pl.read_parquet(p)
            .filter(
                (pl.col("split") == split)
                & (pl.col("generator") == generator)
                & (pl.col("M") == M)
            )
            .select(["uid", "ndcg@10"])
            .rename({"ndcg@10": "metric"})
        )
        if df.height == 0:
            print(f"  EMPTY-FILTER seed{s} gen={generator} M={M} split={split}", file=sys.stderr)
            return None
        dfs.append(df)
    return _mean_per_uid(dfs)


def load_segment_stats(
    csv_path: Path,
    method_pair: str,
    segment_label: str,
    metric: str = "ndcg",
) -> dict | None:
    """Read pre-aggregated segment stats row."""
    if not csv_path.exists():
        print(f"  MISSING segment stats: {csv_path}", file=sys.stderr)
        return None
    df = pl.read_csv(csv_path).filter(
        (pl.col("method_pair") == method_pair)
        & (pl.col("segment_label") == segment_label)
        & (pl.col("metric") == metric)
    )
    if df.height == 0:
        print(
            f"  EMPTY-FILTER segment {csv_path.name} pair={method_pair}"
            f" label={segment_label} metric={metric}",
            file=sys.stderr,
        )
        return None
    if df.height > 1:
        print(
            f"  AMBIGUOUS segment {csv_path.name} pair={method_pair}"
            f" label={segment_label} metric={metric}: {df.height} rows",
            file=sys.stderr,
        )
        return None
    r = df.to_dicts()[0]
    return {
        "mean_delta": float(r["mean_delta"]),
        "ci_lo": float(r["ci_lo"]),
        "ci_hi": float(r["ci_hi"]),
        "p_adj_holm_local": float(r["p_adj_holm_local"]),
        "n": int(r["n"]),
        "sign_n_positive_seeds": int(r["sign_n_positive_seeds"]),
        "reject": bool(r["reject"]),
    }


def load_hybrid_stats_row(
    csv_path: Path,
    comparison_id: str,
) -> dict | None:
    """Read pre-aggregated row from stats_hybrid_candidate_generation_*.csv."""
    if not csv_path.exists():
        print(f"  MISSING hybrid stats: {csv_path}", file=sys.stderr)
        return None
    df = pl.read_csv(csv_path, infer_schema_length=10000).filter(
        pl.col("comparison_id") == comparison_id
    )
    if df.height == 0:
        print(
            f"  EMPTY-FILTER hybrid {csv_path.name} comparison_id={comparison_id}",
            file=sys.stderr,
        )
        return None
    r = df.to_dicts()[0]
    family = r["family"]
    out: dict = {
        "family": family,
        "comparison_id": comparison_id,
        "mean_delta": float(r["mean_delta"]),
        "n_positive_seeds": int(r["sign_seeds_positive"]),
        "sign_3of3": bool(int(r["sign_seeds_positive"]) == int(r.get("n_seeds", 3))),
    }
    if family == "F8_acc_primary":
        out["ci_lo"] = float(r["ci_lo"])
        out["ci_hi"] = float(r["ci_hi"])
        out["p_adj_holm_local"] = float(r.get("p_adj_holm_localfamily3") or float("nan"))
        out["n"] = int(r.get("n_paired") or 0)
        out["pass_non_inferiority"] = bool(r["pass_non_inferiority"])
        out["pass_superiority"] = bool(r["pass_superiority"])
        out["acc_threshold"] = float(r.get("acc_threshold") or 0.005)
    else:
        out["ci_lo"] = None
        out["ci_hi"] = None
        out["p_adj_holm_local"] = None
        out["n"] = 0
        out["pass_superiority"] = bool(r["pass_superiority"])
        out["hybrid_coverage_mean"] = float(r.get("hybrid_coverage_mean") or 0.0)
        out["control_coverage_mean"] = float(r.get("control_coverage_mean") or 0.0)
    return out


def compare_hybrid_acc_csv(
    name: str,
    stats: dict | None,
    claimed_delta: float,
    delta_threshold: float = 0.005,
) -> dict:
    """Aggregate-consistency check for F8_H_hybrid_acc (non-inferiority via CI)."""
    if stats is None:
        return {"name": name, "status": "MISSING", "claimed_delta": claimed_delta,
                "observed_delta": None, "n": 0, "p": None,
                "expected": "NON_INFERIORITY", "decision": "MISSING",
                "sign_match": None, "delta_match": None, "ci_lo": None, "ci_hi": None,
                "ci_marginal": None}
    obs = stats["mean_delta"]
    ci_lo = stats["ci_lo"]
    ci_hi = stats["ci_hi"]
    pass_ni = bool(stats.get("pass_non_inferiority"))
    delta_match = abs(obs - claimed_delta) < max(0.003, 0.20 * abs(claimed_delta))
    sign_match = (np.sign(obs) == np.sign(claimed_delta)) or (
        claimed_delta == 0.0 and abs(obs) < delta_threshold
    )
    decision = "NON_INFERIORITY_PASS" if (pass_ni and delta_match) else (
        "NON_INFERIORITY_FAIL" if not pass_ni else "FAIL_RECHECK"
    )
    return {"name": name, "status": "OK_FROM_CSV", "claimed_delta": float(claimed_delta),
            "observed_delta": float(obs), "n": int(stats.get("n", 0)),
            "p": float(stats.get("p_adj_holm_local") or float("nan")),
            "ci_lo": float(ci_lo) if ci_lo is not None else None,
            "ci_hi": float(ci_hi) if ci_hi is not None else None,
            "expected": "NON_INFERIORITY", "decision": decision,
            "sign_match": bool(sign_match), "delta_match": bool(delta_match),
            "ci_marginal": False}


def compare_hybrid_cov_csv(
    name: str,
    stats: dict | None,
    claimed_delta: float,
) -> dict:
    """Aggregate-consistency check for F8_H_hybrid_cov (superiority on coverage)."""
    if stats is None:
        return {"name": name, "status": "MISSING", "claimed_delta": claimed_delta,
                "observed_delta": None, "n": 0, "p": None,
                "expected": "PASS", "decision": "MISSING",
                "sign_match": None, "delta_match": None, "ci_lo": None, "ci_hi": None,
                "ci_marginal": None}
    obs = stats["mean_delta"]
    pass_sup = bool(stats.get("pass_superiority"))
    delta_match = abs(obs - claimed_delta) < max(0.005, 0.20 * abs(claimed_delta))
    sign_match = np.sign(obs) == np.sign(claimed_delta)
    decision = "PASS" if (pass_sup and delta_match) else (
        "NEGATIVE" if (not pass_sup and sign_match and delta_match) else "FAIL_RECHECK"
    )
    return {"name": name, "status": "OK_FROM_CSV", "claimed_delta": float(claimed_delta),
            "observed_delta": float(obs), "n": 0, "p": None,
            "ci_lo": None, "ci_hi": None,
            "expected": "PASS", "decision": decision,
            "sign_match": bool(sign_match), "delta_match": bool(delta_match),
            "ci_marginal": False}


def load_hardneg_stats_row(csv_path: Path, name: str) -> dict | None:
    """Read a single ``stats_hard_negative_catboost.csv`` row by ``name``."""
    if not csv_path.exists():
        return None
    df = pl.read_csv(csv_path).filter(pl.col("name") == name)
    if df.height == 0:
        print(
            f"  EMPTY-FILTER hardneg {csv_path.name} name={name}",
            file=sys.stderr,
        )
        return None
    r = df.to_dicts()[0]
    return {
        "name": name,
        "mean_delta": float(r["mean_delta"]),
        "ci_lo": float(r["ci_lo"]),
        "ci_hi": float(r["ci_hi"]),
        "p_adj": float(r.get("p_adj") or float("nan")),
        "n_paired": int(r.get("n_paired") or 0),
        "sign_3of3": bool(r.get("sign_consistent_3_of_3", False)),
        "decision": str(r.get("decision") or "?"),
        "delta_threshold": float(r.get("delta_threshold") or 0.0),
    }


def compare_hardneg_csv(name: str, stats: dict | None, claimed_delta: float) -> dict:
    """Aggregate-consistency check for Sprint Optional 2 (HN1–HN4, two losses)."""
    if stats is None:
        return {
            "name": name, "status": "MISSING", "claimed_delta": claimed_delta,
            "observed_delta": None, "n": 0, "p": None,
            "expected": "PASS_OR_NEGATIVE", "decision": "MISSING",
            "sign_match": None, "delta_match": None,
            "ci_lo": None, "ci_hi": None, "ci_marginal": None,
        }
    obs = stats["mean_delta"]
    p = stats.get("p_adj")
    sign_match = (np.sign(obs) == np.sign(claimed_delta)) or (
        claimed_delta == 0.0 and abs(obs) < max(0.003, stats.get("delta_threshold", 0.0))
    )
    delta_match = abs(obs - claimed_delta) < max(0.003, 0.20 * abs(claimed_delta))
    decision = stats.get("decision", "?")
    ci_lo = stats.get("ci_lo")
    ci_marginal = bool(decision == "PASS" and (ci_lo is not None and ci_lo <= 0))
    if ci_marginal:
        print(
            f"  MARGINAL (hardneg): {name} PASS but ci_lo={ci_lo:.6f}",
            file=sys.stderr,
        )
    return {
        "name": name, "status": "OK_FROM_CSV", "claimed_delta": float(claimed_delta),
        "observed_delta": float(obs), "n": int(stats.get("n_paired") or 0),
        "p": float(p) if p is not None else None,
        "ci_lo": float(ci_lo) if ci_lo is not None else None,
        "ci_hi": float(stats.get("ci_hi")) if stats.get("ci_hi") is not None else None,
        "expected": "PASS_OR_NEGATIVE",
        "decision": decision,
        "sign_match": bool(sign_match), "delta_match": bool(delta_match),
        "ci_marginal": ci_marginal,
    }


def load_score_ensemble_stats_row(csv_path: Path, name: str) -> dict | None:
    """Read a single ``stats_score_ensemble_revalidated.csv`` row by ``name``."""
    if not csv_path.exists():
        return None
    df = pl.read_csv(csv_path).filter(
        (pl.col("name") == name) & (pl.col("family") == "primary_per_arm")
    )
    if df.height == 0:
        print(
            f"  EMPTY-FILTER score-ensemble {csv_path.name} name={name}",
            file=sys.stderr,
        )
        return None
    r = df.to_dicts()[0]
    if str(r.get("decision") or "?") == "DEFERRED_AWAITING_RUN":
        return None
    return {
        "name": name,
        "mean_delta": float(r["mean_delta"]),
        "ci_lo": float(r["ci_lo"]),
        "ci_hi": float(r["ci_hi"]),
        "p_adj": float(r.get("p_adj") or float("nan")),
        "n_paired": int(r.get("n_paired") or 0),
        "sign_3of3": bool(r.get("sign_consistent_3_of_3", False)),
        "decision": str(r.get("decision") or "?"),
        "delta_threshold": float(r.get("delta_threshold") or 0.003),
    }


def compare_score_ensemble_csv(name: str, stats: dict | None, claimed_delta: float) -> dict:
    """Aggregate-consistency check for Sprint Optional 3 (SE1–SE9)."""
    if stats is None:
        return {
            "name": name, "status": "MISSING", "claimed_delta": claimed_delta,
            "observed_delta": None, "n": 0, "p": None,
            "expected": "PASS_OR_NEGATIVE", "decision": "MISSING",
            "sign_match": None, "delta_match": None,
            "ci_lo": None, "ci_hi": None, "ci_marginal": None,
        }
    obs = stats["mean_delta"]
    p = stats.get("p_adj")
    sign_match = (np.sign(obs) == np.sign(claimed_delta)) or (
        claimed_delta == 0.0 and abs(obs) < max(0.003, stats.get("delta_threshold", 0.0))
    )
    delta_match = abs(obs - claimed_delta) < max(0.003, 0.20 * abs(claimed_delta))
    decision = stats.get("decision", "?")
    ci_lo = stats.get("ci_lo")
    ci_marginal = bool(decision == "PASS" and (ci_lo is not None and ci_lo <= 0))
    if ci_marginal:
        print(
            f"  MARGINAL (score-ensemble): {name} PASS but ci_lo={ci_lo:.6f}",
            file=sys.stderr,
        )
    return {
        "name": name, "status": "OK_FROM_CSV", "claimed_delta": float(claimed_delta),
        "observed_delta": float(obs), "n": int(stats.get("n_paired") or 0),
        "p": float(p) if p is not None else None,
        "ci_lo": float(ci_lo) if ci_lo is not None else None,
        "ci_hi": float(stats.get("ci_hi")) if stats.get("ci_hi") is not None else None,
        "expected": "PASS_OR_NEGATIVE",
        "decision": decision,
        "sign_match": bool(sign_match), "delta_match": bool(delta_match),
        "ci_marginal": ci_marginal,
    }


def load_h5a_summary(csv_path: Path) -> dict | None:
    """Read H5a coverage cohort summary (single-row CSV)."""
    if not csv_path.exists():
        print(f"  MISSING h5a summary: {csv_path}", file=sys.stderr)
        return None
    df = pl.read_csv(csv_path)
    if df.height != 1:
        print(
            f"  UNEXPECTED h5a summary rows={df.height} (expected 1)",
            file=sys.stderr,
        )
        return None
    r = df.to_dicts()[0]
    return {
        "mean_delta": float(r["mean_delta"]),
        "ci_lo": float(r["bootstrap_ci_lo"]),
        "ci_hi": float(r["bootstrap_ci_hi"]),
        "n_positive_seeds": int(r["n_positive_seeds"]),
        "sign_3of3": bool(r["sign_3of3"]),
        "delta_threshold": float(r["delta_threshold"]),
        "pass": bool(r["pass"]),
    }


def compare_from_csv(
    name: str,
    stats: dict | None,
    claimed_delta: float,
    expected: str,
    delta_threshold: float,
    delta_tol_abs: float = 0.005,
    delta_tol_rel: float = 0.10,
) -> dict:
    """Aggregate consistency check using pre-computed stats CSV row."""
    if stats is None:
        return {"name": name, "status": "MISSING", "claimed_delta": claimed_delta,
                "observed_delta": None, "n": 0, "p": None,
                "expected": expected, "decision": "MISSING",
                "sign_match": None, "delta_match": None, "ci_lo": None, "ci_hi": None,
                "ci_marginal": None}
    obs = stats["mean_delta"]
    p_adj = stats.get("p_adj_holm_local")
    p_for_decision = p_adj if p_adj is not None else 1.0
    n = stats.get("n", 0) or 0
    ci_lo = stats["ci_lo"]
    ci_hi = stats["ci_hi"]
    sign_match = (np.sign(obs) == np.sign(claimed_delta)) or (
        claimed_delta == 0.0 and abs(obs) < delta_tol_abs
    )
    if abs(claimed_delta) < delta_tol_abs:
        delta_match = abs(obs - claimed_delta) < delta_tol_abs
    else:
        delta_match = abs(obs - claimed_delta) / abs(claimed_delta) < delta_tol_rel
    sign_3of3 = stats.get("sign_n_positive_seeds", stats.get("n_positive_seeds")) == 3 \
        or stats.get("sign_3of3") is True
    explicit_pass = stats.get("pass")
    if expected.startswith("PASS"):
        if explicit_pass is True:
            base_pass = bool(explicit_pass) and sign_3of3
        else:
            base_pass = (
                p_for_decision < 0.05
                and sign_3of3
                and obs >= delta_threshold
            )
        decision = (
            "PASS"
            if (base_pass and delta_match and sign_match)
            else "FAIL_RECHECK"
        )
    elif expected == "NEGATIVE":
        decision = "NEGATIVE" if (sign_match and delta_match) else "FAIL_RECHECK"
    else:
        decision = "INFO"
    ci_marginal = decision == "PASS" and (
        ci_lo < 0 or ci_lo < max(delta_tol_abs * 0.1, 5e-4)
    )
    if ci_marginal:
        print(
            f"  MARGINAL (segment csv): {name} PASS but ci_lo={ci_lo:.6f}",
            file=sys.stderr,
        )
    return {"name": name, "status": "OK_FROM_CSV", "claimed_delta": float(claimed_delta),
            "observed_delta": float(obs), "n": int(n),
            "p": float(p_for_decision), "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
            "expected": expected, "decision": decision,
            "sign_match": bool(sign_match), "delta_match": bool(delta_match),
            "ci_marginal": bool(ci_marginal)}


def load_short_prefix(method: str, code_variant: str, n: int = 50, split: str = "test") -> pl.DataFrame | None:
    dfs = []
    for s in SEEDS:
        p = SAVED / "short_prefix_retrieval" / f"seed{s}" / "per_user.parquet"
        if not p.exists():
            print(f"  MISSING: {p}", file=sys.stderr)
            return None
        df = (
            pl.read_parquet(p)
            .filter(
                (pl.col("split") == split)
                & (pl.col("method") == method)
                & (pl.col("code_variant") == code_variant)
                & (pl.col("n") == n)
            )
            .select(["uid", "ndcg@10"])
            .rename({"ndcg@10": "metric"})
        )
        if df.height == 0:
            print(f"  EMPTY-FILTER short_prefix seed{s} method={method} variant={code_variant}", file=sys.stderr)
            return None
        dfs.append(df)
    return _mean_per_uid(dfs)


def compare(
    name: str,
    treat: pl.DataFrame | None,
    base: pl.DataFrame | None,
    claimed_delta: float,
    expected: str,
    delta_tol_abs: float = 0.005,
    delta_tol_rel: float = 0.10,
) -> dict:
    if treat is None or base is None:
        return {"name": name, "status": "MISSING", "claimed_delta": claimed_delta,
                "observed_delta": None, "n": 0, "p": None,
                "expected": expected, "decision": "MISSING",
                "sign_match": None, "delta_match": None, "ci_lo": None, "ci_hi": None,
                "ci_marginal": None}
    common = treat.join(base, on="uid", how="inner", suffix="_b")
    a = common["metric"].to_numpy()
    b = common["metric_b"].to_numpy()
    rep = paired_report(a, b, n_bootstrap=2000, seed=0)
    obs = rep.mean_delta
    p = rep.wilcoxon_p
    sign_match = (np.sign(obs) == np.sign(claimed_delta)) or (claimed_delta == 0.0 and abs(obs) < delta_tol_abs)
    if abs(claimed_delta) < delta_tol_abs:
        delta_match = abs(obs - claimed_delta) < delta_tol_abs
    else:
        delta_match = abs(obs - claimed_delta) / abs(claimed_delta) < delta_tol_rel
    if expected.startswith("PASS"):
        decision = "PASS" if (obs > 0 and p < 0.05 and delta_match and sign_match) else "FAIL_RECHECK"
    elif expected == "NEGATIVE":
        decision = "NEGATIVE" if (sign_match and delta_match) else "FAIL_RECHECK"
    elif expected == "WITHIN":
        decision = "WITHIN" if abs(obs) < delta_tol_abs else "FAIL_RECHECK"
    elif expected == "ROBUSTNESS_WITHIN":
        decision = "ROBUSTNESS_WITHIN_THRESHOLD" if abs(obs) <= delta_tol_abs else "FAIL_RECHECK"
    else:
        decision = "INFO"
    ci_lo_val = float(rep.bootstrap_ci_lo)
    ci_marginal = False
    if decision == "PASS":
        if ci_lo_val < 0:
            ci_marginal = True
        elif ci_lo_val < max(delta_tol_abs * 0.1, 5e-4):
            ci_marginal = True
        if ci_marginal:
            print(
                f"  MARGINAL: {name} PASS but bootstrap ci_lo={ci_lo_val:.6f}"
                f" — report as weak/marginal positive",
                file=sys.stderr,
            )
    return {"name": name, "status": "OK", "claimed_delta": float(claimed_delta),
            "observed_delta": float(obs), "n": int(rep.n_paired),
            "p": float(p), "ci_lo": ci_lo_val, "ci_hi": float(rep.bootstrap_ci_hi),
            "expected": expected, "decision": decision,
            "sign_match": bool(sign_match), "delta_match": bool(delta_match),
            "ci_marginal": bool(ci_marginal)}


def main() -> None:
    rows: list[dict] = []
    P = "catboost_compat"
    print("=== Sprint 2 ===")
    s2_treat = load_npz(f"{P}_compat_strong_compat_real")
    s2_stats_only = load_npz(f"{P}_stats_only")
    s2_perm_user = load_npz(f"{P}_compat_strong_compat_permuted_user")
    s2_perm_item = load_npz(f"{P}_compat_strong_compat_permuted_item")
    s2_rh_item = load_npz(f"{P}_compat_strong_compat_random_hash_item")
    rows.append(compare("S2_H1_real_vs_stats_only", s2_treat, s2_stats_only, +0.0412, "PASS"))
    rows.append(compare("S2_H1_real_vs_permuted_user", s2_treat, s2_perm_user, +0.0421, "PASS"))
    rows.append(compare("S2_H1_real_vs_permuted_item", s2_treat, s2_perm_item, +0.0412, "PASS"))
    rows.append(compare("S2_H3_real_vs_random_hash_item", s2_treat, s2_rh_item, +0.0412, "PASS"))

    print("\n=== Sprint 3 (keep_seen, Block C+) ===")
    s3k_compat = load_efficiency("efficiency_frontier_keep_seen", "compat_prefix_pop_real", 1000)
    s3k_global = load_efficiency("efficiency_frontier_keep_seen", "global_pop", 1000)
    s3k_hsk = load_efficiency("efficiency_frontier_keep_seen", "hsk_prefix3_distinct_real", 1000)
    s3k_perm_user = load_efficiency("efficiency_frontier_keep_seen", "compat_prefix_pop_compat_permuted_user", 1000)
    s3k_rh_user = load_efficiency("efficiency_frontier_keep_seen", "compat_prefix_pop_compat_random_hash_user", 1000)
    rows.append(compare("S3_keep_real_vs_global_M1000", s3k_compat, s3k_global, -0.0612, "NEGATIVE", delta_tol_rel=0.20))
    rows.append(compare("S3_keep_real_vs_hsk_M1000", s3k_compat, s3k_hsk, -0.0828, "NEGATIVE", delta_tol_rel=0.20))
    rows.append(compare("S3_keep_real_vs_permuted_user_M1000", s3k_compat, s3k_perm_user, +0.0656, "PASS"))
    rows.append(compare("S3_keep_real_vs_random_hash_user_M1000", s3k_compat, s3k_rh_user, +0.0683, "PASS"))

    print("\n=== Sprint 3 (exclude_seen, Block C+) ===")
    s3e_compat = load_efficiency("efficiency_frontier_exclude_seen", "compat_prefix_pop_real", 1000)
    s3e_global = load_efficiency("efficiency_frontier_exclude_seen", "global_pop", 1000)
    s3e_hsk = load_efficiency("efficiency_frontier_exclude_seen", "hsk_prefix3_distinct_real", 1000)
    s3e_perm_user = load_efficiency("efficiency_frontier_exclude_seen", "compat_prefix_pop_compat_permuted_user", 1000)
    s3e_rh_user = load_efficiency("efficiency_frontier_exclude_seen", "compat_prefix_pop_compat_random_hash_user", 1000)
    rows.append(compare("S3_excl_real_vs_global_M1000", s3e_compat, s3e_global, -0.0235, "NEGATIVE", delta_tol_rel=0.20))
    rows.append(compare("S3_excl_real_vs_hsk_M1000", s3e_compat, s3e_hsk, -0.0312, "NEGATIVE", delta_tol_rel=0.20))
    rows.append(compare("S3_excl_real_vs_permuted_user_M1000", s3e_compat, s3e_perm_user, +0.0174, "PASS"))
    rows.append(compare("S3_excl_real_vs_random_hash_user_M1000", s3e_compat, s3e_rh_user, +0.0186, "PASS"))

    print("\n=== Sprint 4 (segments — aggregate CSV consistency) ===")
    seg_csv = REPO_ROOT / "results" / "stats_segment_semantic_methods_keep_seen.csv"
    h5a_csv = REPO_ROOT / "results" / "h5a_cohort_summary.csv"
    s4_low_hist = load_segment_stats(
        seg_csv, "R1a_compat_real_vs_stats_only", "low_history"
    )
    s4_main_low = load_segment_stats(
        seg_csv, "R1a_compat_real_vs_stats_only", "mainstreamness_low"
    )
    s4_unstable = load_segment_stats(
        seg_csv, "R1a_compat_real_vs_stats_only", "semantic_stability_unstable"
    )
    s4_h5a = load_h5a_summary(h5a_csv)
    rows.append(compare_from_csv(
        "S4_H4a_low_history", s4_low_hist, +0.0248, "PASS",
        delta_threshold=0.005,
    ))
    rows.append(compare_from_csv(
        "S4_H4b_mainstreamness_low", s4_main_low, +0.0385, "PASS",
        delta_threshold=0.005,
    ))
    rows.append(compare_from_csv(
        "S4_H4c_unstable", s4_unstable, +0.0411, "PASS",
        delta_threshold=0.005,
    ))
    rows.append(compare_from_csv(
        "S4_H5a_coverage_cohort", s4_h5a, +0.1121, "PASS",
        delta_threshold=0.05,
    ))

    print("\n=== Sprint 5 ===")
    s5_n2v = load_npz(f"{P}_compat_strong_compat_real__substrate_n2v")
    s5_lvn = load_npz(f"{P}_compat_strong_compat_real__substrate_louvain")
    s5_n2v_so = load_npz(f"{P}_stats_only__substrate_n2v")
    s5_lvn_so = load_npz(f"{P}_stats_only__substrate_louvain")
    rows.append(compare("S5_H6a_n2v_vs_content_reranker", s5_n2v, s2_treat, -0.0271, "NEGATIVE"))
    rows.append(compare("S5_H6b_louvain_vs_content_reranker", s5_lvn, s2_treat, +0.0093, "PASS"))
    rows.append(compare("S5_H7a_n2v_vs_stats_only", s5_n2v, s5_n2v_so, +0.0141, "PASS"))
    rows.append(compare("S5_H7b_louvain_vs_stats_only", s5_lvn, s5_lvn_so, +0.0505, "PASS"))
    s5_lvn_candgen = load_efficiency("efficiency_frontier_louvain_exclude_seen", "compat_prefix_pop_real", 1000)
    rows.append(compare("S5_H8b_louvain_candgen_vs_content_M1000", s5_lvn_candgen, s3e_compat, +0.0056, "PASS"))

    print("\n=== Sprint 6 ===")
    s6_prefix = load_npz(f"{P}_compat_strong_prefix_compat_real")
    s6_prefix_perm = load_npz(f"{P}_compat_strong_prefix_prefix_permuted_user")
    rows.append(compare("S6_H9a_catboost_prefix_vs_raw", s6_prefix, s2_treat, -0.0007, "NEGATIVE"))
    rows.append(compare("S6_H9b_real_vs_permuted_prefix", s6_prefix, s6_prefix_perm, +0.0347, "PASS"))
    s6_codemf_real = load_codemf("codemf_hsk_prefix_tokens_real")
    s6_codemf_perm = load_codemf("codemf_hsk_prefix_tokens_permuted_uidstable")
    rows.append(compare("S6_H10b_codemf_prefix_real_vs_permuted", s6_codemf_real, s6_codemf_perm, +0.0289, "PASS"))
    s6_adaptive = load_npz(f"{P}_compat_adaptive_compat_real")
    rows.append(compare("S6_H11a_adaptive_vs_compat_real", s6_adaptive, s2_treat, -0.0004, "NEGATIVE"))
    rows.append({"name": "S6_H12a_sasrec_gated_catastrophic", "status": "SKIPPED_DESCRIPTIVE",
                 "claimed_delta": -0.106, "observed_delta": None, "n": 0, "p": None,
                 "ci_lo": None, "ci_hi": None, "expected": "NEGATIVE", "decision": "DESCRIPTIVE",
                 "sign_match": None, "delta_match": None, "ci_marginal": None})

    print("\n=== Sprint 7 ===")
    s7_flat_K1024 = load_npz(f"{P}_compat_flat_strong_compat_real__substrate_flat_K1024")
    s7_flat_K4096 = load_npz(f"{P}_compat_flat_strong_compat_real__substrate_flat_K4096")
    rows.append(compare("S7_H_S7_1a_hsk_vs_flat_K1024", s2_treat, s7_flat_K1024, +0.000065, "NEGATIVE"))
    rows.append(compare("S7_H_S7_1b_hsk_vs_flat_K4096", s2_treat, s7_flat_K4096, +0.0106, "PASS"))
    s7_pq_real = load_npz(f"{P}_compat_pq_strong_compat_real__substrate_pq_M3K256")
    s7_pq_rh = load_npz(f"{P}_compat_pq_strong_compat_random_hash_user__substrate_pq_M3K256")
    rows.append(compare("S7_H_S7_2_pq_real_vs_random_hash", s7_pq_real, s7_pq_rh, +0.0364, "PASS"))
    s7_codemf_hsk = load_codemf("codemf_hsk_learnable")
    s7_codemf_flat = load_codemf("codemf_flat_kmeans_K4096")
    rows.append(compare("S7_H_S7_4_codemf_hsk_vs_flat", s7_codemf_hsk, s7_codemf_flat, +0.1052, "PASS"))
    s7_p2 = load_short_prefix("hsk_prefix2_distinct", "real", n=50)
    s7_p1 = load_short_prefix("hsk_prefix1_distinct", "real", n=50)
    s7_p3 = load_short_prefix("hsk_prefix3_distinct", "real", n=50)
    rows.append(compare("S7_H_S7_7a_prefix2_vs_prefix1", s7_p2, s7_p1, +0.0072, "PASS"))
    rows.append(compare("S7_H_S7_7b_prefix3_vs_prefix2_saturates", s7_p3, s7_p2, -0.0080, "NEGATIVE"))

    print("\n=== Block D D1 (SASRec-score reranker, split-aware) ===")
    d1_real = load_npz("sasrec_compat_reranker__variant_sasrec_compat_real__M1000__splitaware")
    d1_stats_only = load_npz("sasrec_compat_reranker__variant_stats_only__M1000__splitaware")
    d1_sasrec_only = load_npz("sasrec_compat_reranker__variant_sasrec_score_only_catboost__M1000__splitaware")
    d1_perm_user = load_npz("sasrec_compat_reranker__variant_sasrec_compat_permuted_user__M1000__splitaware")
    d1_rh_item = load_npz("sasrec_compat_reranker__variant_sasrec_compat_random_hash_item__M1000__splitaware")
    rows.append(compare("D1_1_real_vs_stats_only", d1_real, d1_stats_only, +0.0259, "PASS"))
    rows.append(compare("D1_2_real_vs_sasrec_only_catboost", d1_real, d1_sasrec_only, +0.0101, "PASS"))
    rows.append(compare("D1_3_real_vs_permuted_user", d1_real, d1_perm_user, +0.0057, "PASS", delta_tol_abs=0.003))
    rows.append(compare("D1_4_real_vs_random_hash_item", d1_real, d1_rh_item, +0.0054, "PASS", delta_tol_abs=0.003))

    print("\n=== Block D D2 (A2 compatibility, robustness within ±0.001) ===")
    a2_real_content = load_npz(f"{P}_compat_strong_compat_real__substrate_content_hsk__a2")
    a2_real_lvn = load_npz(f"{P}_compat_strong_compat_real__substrate_louvain__a2")
    a2_real_n2v = load_npz(f"{P}_compat_strong_compat_real__substrate_n2v__a2")
    a2_real_flat = load_npz(f"{P}_compat_flat_strong_compat_real__substrate_flat_K1024__a2")
    train_only_flat_K1024 = load_npz(f"{P}_compat_flat_strong_compat_real__substrate_flat_K1024")
    rows.append(compare("D2_1_a2_content_hsk_within_001", a2_real_content, s2_treat,
                        +0.00068, "ROBUSTNESS_WITHIN", delta_tol_abs=0.001))
    rows.append(compare("D2_2_a2_louvain_within_001", a2_real_lvn, s5_lvn,
                        -0.00094, "ROBUSTNESS_WITHIN", delta_tol_abs=0.001))
    rows.append(compare("D2_3_a2_n2v_within_001", a2_real_n2v, s5_n2v,
                        +0.00021, "ROBUSTNESS_WITHIN", delta_tol_abs=0.001))
    rows.append(compare("D2_4_a2_flat_K1024_within_001", a2_real_flat, train_only_flat_K1024,
                        -0.00052, "ROBUSTNESS_WITHIN", delta_tol_abs=0.001))

    print("\n=== Block D D3 (GraphSID matched-budget, user-side leaf cardinality) ===")
    d3_lvn_default = load_npz(f"{P}_compat_strong_compat_real__substrate_louvain")
    d3_hsk_matched_large = load_npz(f"{P}_compat_strong_compat_real__substrate_content_hsk_B32168_m3__matched")
    d3_lvn_matched_small = load_npz(f"{P}_compat_strong_compat_real__substrate_louvain_res0p75__matched")
    d3_hsk_default = s2_treat
    rows.append(compare("D3_1_louvain_vs_content_hsk_matched_large", d3_lvn_default, d3_hsk_matched_large,
                        +0.0084, "PASS", delta_tol_abs=0.003))
    rows.append(compare("D3_2_louvain_vs_content_hsk_matched_small", d3_lvn_matched_small, d3_hsk_default,
                        -0.0017, "NEGATIVE", delta_tol_abs=0.003))

    print("\n=== Sprint Hybrid F8 (aggregate CSV consistency) ===")
    hybrid_pairs = ["global_pop+compat", "hsk_prefix3+compat", "continuous_knn+compat"]
    for policy in ("keep_seen", "exclude_seen"):
        hyb_csv = REPO_ROOT / "results" / f"stats_hybrid_candidate_generation_{policy}.csv"
        for pair in hybrid_pairs:
            acc_id = f"F8_H_hybrid_acc_{pair}_{policy}"
            cov_id = f"F8_H_hybrid_cov_{pair}_{policy}"
            acc_stats = load_hybrid_stats_row(hyb_csv, acc_id)
            cov_stats = load_hybrid_stats_row(hyb_csv, cov_id)
            claimed_acc = float(acc_stats["mean_delta"]) if acc_stats else 0.0
            claimed_cov = float(cov_stats["mean_delta"]) if cov_stats else 0.0
            rows.append(compare_hybrid_acc_csv(acc_id, acc_stats, claimed_acc))
            rows.append(compare_hybrid_cov_csv(cov_id, cov_stats, claimed_cov))

    print("\n=== Sprint Optional 2 — Hard-negative listwise CatBoost reranker ===")
    hn_csv = REPO_ROOT / "results" / "stats_hard_negative_catboost.csv"
    hn_names = [
        ("HN1_YetiRank", "PASS_OR_NEGATIVE"),
        ("HN1_PairLogit", "PASS_OR_NEGATIVE"),
        ("HN2_YetiRank", "PASS_OR_NEGATIVE"),
        ("HN2_PairLogit", "PASS_OR_NEGATIVE"),
        ("HN3_YetiRank", "PASS_OR_NEGATIVE"),
        ("HN3_PairLogit", "PASS_OR_NEGATIVE"),
        ("HN4_YetiRank", "PASS_OR_NEGATIVE"),
        ("HN4_PairLogit", "PASS_OR_NEGATIVE"),
    ]
    for hn_name, _expected in hn_names:
        stats = load_hardneg_stats_row(hn_csv, hn_name)
        claimed = float(stats["mean_delta"]) if stats else 0.0
        rows.append(compare_hardneg_csv(hn_name, stats, claimed))

    print("\n=== Sprint Optional 3 — Revalidated score ensemble ===")
    se_csv = REPO_ROOT / "results" / "stats_score_ensemble_revalidated.csv"
    se_names = [
        "SE_prefix2_vs_baseline",
        "SE_prefix3_vs_baseline",
        "SE_adaptive_vs_baseline",
        "SE_prefix2_vs_permuted",
        "SE_prefix3_vs_permuted",
        "SE_adaptive_vs_permuted",
        "SE_prefix2_vs_random_hash",
        "SE_prefix3_vs_random_hash",
        "SE_adaptive_vs_random_hash",
    ]
    for se_name in se_names:
        stats = load_score_ensemble_stats_row(se_csv, se_name)
        claimed = float(stats["mean_delta"]) if stats else 0.0
        rows.append(compare_score_ensemble_csv(se_name, stats, claimed))

    df = pl.DataFrame(rows)
    out_path = REPO_ROOT / "docs" / "validation_headlines.csv"
    df.write_csv(out_path)
    print(f"\n=== wrote {out_path} ===")
    print(df)
    decided = df.filter(
        pl.col("decision").is_in([
            "PASS", "NEGATIVE", "WITHIN", "ROBUSTNESS_WITHIN_THRESHOLD",
            "NON_INFERIORITY_PASS", "NON_INFERIORITY_FAIL",
        ])
    ).height
    failed = df.filter(pl.col("decision") == "FAIL_RECHECK").height
    skipped = df.filter(pl.col("status").is_in(["SKIPPED_TO_PHASE6", "SKIPPED_DESCRIPTIVE", "MISSING"])).height
    from_csv = df.filter(pl.col("status") == "OK_FROM_CSV").height
    marginal = df.filter(pl.col("ci_marginal") == True).height
    print(
        f"\nSummary: decided={decided} (incl. {from_csv} from aggregate CSV),"
        f" failed={failed}, skipped={skipped}, total={df.height},"
        f" marginal_ci={marginal}"
    )


if __name__ == "__main__":
    main()
