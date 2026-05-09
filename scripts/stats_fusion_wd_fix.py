"""Paired Wilcoxon and bootstrap statistics for the weight-decay-fixed fusion runs."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.stats.multitest import holm_pvalues  # noqa: E402
from src.stats.paired import _bootstrap_ci  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


PRIMARY_FAMILY_SIZE_LOCAL = 2
PRIMARY_FAMILY_SIZE_CUMULATIVE = 42
ALPHA = 0.05

H_S2_3_RATIO_MIN = 10.0
H_S2_3_TREATMENT_MIN_ABS = 1.0e-2
H_S2_3_LEGACY_MAX_ABS = 1.0e-3


@dataclass(frozen=True)
class Comparison:
    cmp_id: str
    block: str
    treatment_template: str
    baseline_template: str
    delta_threshold: float
    n_min: int
    source: str = "parquet"
    direction: str = "greater"


def _load_per_user_parquet(run_dir: Path, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    """Load (uids, ndcg) from saved/<run>/per_user.parquet for given split."""
    p = run_dir / "per_user.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    import polars as pl
    df = pl.read_parquet(p).filter(pl.col("split") == split)
    ndcg_col = "ndcg" if "ndcg" in df.columns else "ndcg@10"
    return df["uid"].to_numpy().astype(np.int64), df[ndcg_col].to_numpy().astype(np.float64)


def _aligned_pairs(
    treat: tuple[np.ndarray, np.ndarray], base: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect uids within one seed → (common_uid, t_v_aligned, b_v_aligned)."""
    t_uid, t_v = treat
    b_uid, b_v = base
    common, t_idx, b_idx = np.intersect1d(t_uid, b_uid, return_indices=True)
    return common.astype(np.int64), t_v[t_idx], b_v[b_idx]


def align_diffs_across_seeds(
    per_seed: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Align per-seed (uid, diff) arrays by uid intersection across all seeds."""
    if not per_seed:
        return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float64)

    sorted_per_seed: list[tuple[np.ndarray, np.ndarray]] = []
    for uid, diff in per_seed:
        order = np.argsort(uid)
        sorted_per_seed.append((uid[order], diff[order]))

    common_uid = sorted_per_seed[0][0]
    for uid, _ in sorted_per_seed[1:]:
        common_uid = np.intersect1d(common_uid, uid)
    if common_uid.size == 0:
        return common_uid.astype(np.int64), np.empty(
            (0, len(sorted_per_seed)), dtype=np.float64
        )

    cols: list[np.ndarray] = []
    for uid, diff in sorted_per_seed:
        pos = np.searchsorted(uid, common_uid)
        if not np.array_equal(uid[pos], common_uid):
            raise RuntimeError(
                "uid alignment failed: searchsorted positions do not match common_uid"
            )
        cols.append(diff[pos])
    return common_uid.astype(np.int64), np.column_stack(cols).astype(np.float64)


def _load_pair(
    cmp: Comparison, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    treat = SAVED_DIR / cmp.treatment_template.format(seed=seed)
    base = SAVED_DIR / cmp.baseline_template.format(seed=seed)
    if not treat.exists() or not base.exists():
        return None
    try:
        t = _load_per_user_parquet(treat)
        b = _load_per_user_parquet(base)
    except FileNotFoundError:
        return None
    return _aligned_pairs(t, b)


def _wilcoxon_paired(t: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank → (p_value, cohen_dz)."""
    from scipy.stats import wilcoxon
    diffs = t - b
    nz = diffs != 0
    if nz.sum() < 5:
        return float("nan"), float("nan")
    res = wilcoxon(t[nz], b[nz], alternative="two-sided", zero_method="wilcox")
    p = float(res.pvalue)
    sd = float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0
    dz = float(diffs.mean() / sd) if sd > 0 else 0.0
    return p, dz


def _decide_status(
    *,
    direction: str,
    mean_delta: float,
    p_adj: float,
    sign_consistent: bool,
    delta_threshold: float,
    n_paired: int,
    n_min: int,
) -> str:
    if n_paired < n_min:
        return "INCONCLUSIVE"
    if direction == "greater":
        if mean_delta >= delta_threshold and p_adj < ALPHA and sign_consistent:
            return "PASS"
        return "NEGATIVE"
    if direction == "less":
        if mean_delta <= -delta_threshold and p_adj < ALPHA and sign_consistent:
            return "PASS"
        return "NEGATIVE"
    if direction == "within":
        if abs(mean_delta) <= delta_threshold and sign_consistent:
            return "PASS"
        return "NEGATIVE"
    return "INCONCLUSIVE"


def _compute_one(
    cmp: Comparison, seeds: list[int], n_bootstrap: int, bootstrap_seed: int
) -> dict:
    per_seed: list[tuple[np.ndarray, np.ndarray]] = []
    per_seed_signs: list[float] = []
    for s in seeds:
        pair = _load_pair(cmp, s)
        if pair is None:
            return {
                "id": cmp.cmp_id,
                "block": cmp.block,
                "n_seeds_loaded": 0,
                "status": "INCONCLUSIVE",
                "note": "missing artefacts (treatment or baseline)",
            }
        uid, t, b = pair
        diff = t - b
        per_seed.append((uid, diff))
        per_seed_signs.append(float(diff.mean()) if diff.size else float("nan"))
    common_uid, diffs_stack = align_diffs_across_seeds(per_seed)
    if common_uid.size == 0:
        return {
            "id": cmp.cmp_id,
            "block": cmp.block,
            "n_seeds_loaded": len(seeds),
            "status": "INCONCLUSIVE",
            "note": "no common uids across seeds after alignment",
        }
    user_mean_diff = diffs_stack.mean(axis=1)
    p_raw, dz = _wilcoxon_paired(
        user_mean_diff,
        np.zeros_like(user_mean_diff),
    )
    mean_delta = float(user_mean_diff.mean())
    sign_consistent = (
        all(s > 0 for s in per_seed_signs) if cmp.direction == "greater"
        else all(s < 0 for s in per_seed_signs) if cmp.direction == "less"
        else True
    )
    ci_lo, ci_hi = _bootstrap_ci(
        user_mean_diff, n_bootstrap=n_bootstrap, alpha=ALPHA, seed=bootstrap_seed
    )
    return {
        "id": cmp.cmp_id,
        "block": cmp.block,
        "n_seeds_loaded": len(seeds),
        "n_paired_users": int(user_mean_diff.size),
        "mean_delta_ndcg10": mean_delta,
        "cohen_dz": dz,
        "p_raw": p_raw,
        "sign_consistent": bool(sign_consistent),
        "delta_threshold": cmp.delta_threshold,
        "n_min": cmp.n_min,
        "direction": cmp.direction,
        "per_seed_signs": per_seed_signs,
        "bootstrap_ci_lo": float(ci_lo),
        "bootstrap_ci_hi": float(ci_hi),
        "bootstrap_ci_covers_zero": bool(ci_lo < 0.0 < ci_hi),
    }


def _extract_code_proj_weight_norm(state: dict) -> float:
    """Read Frobenius norm of code_proj.weight regardless of checkpoint schema."""
    if "code_proj_state_dict" in state:
        return float(state["code_proj_state_dict"]["weight"].norm())
    if "head_state_dict" in state:
        return float(state["head_state_dict"]["code_proj.weight"].norm())
    raise KeyError(
        f"unknown checkpoint schema; keys={sorted(state.keys())} — "
        "neither code_proj_state_dict nor head_state_dict present"
    )


def _evaluate_h_s2_3_attractor_release(seeds: list[int]) -> dict:
    """Descriptive H_S2_3: ||code_proj.weight||_F treatment vs legacy."""
    import torch
    treatment_norms: list[float] = []
    legacy_norms: list[float] = []
    legacy_sources: list[str] = []

    for s in seeds:
        treat_pth = SAVED_DIR / f"fusion_3_1_codewd0_real_seed{s}" / "model_best.pth"
        if not treat_pth.exists():
            return {
                "id": "H_S2_3_attractor_release_diagnostic",
                "family": "sanity_descriptive",
                "decision": "INCONCLUSIVE",
                "note": f"missing treatment checkpoint {treat_pth}",
                "treatment_norms_per_seed": "",
                "legacy_norms_per_seed": "",
                "legacy_sources_per_seed": "",
            }
        state = torch.load(treat_pth, map_location="cpu", weights_only=True)
        treatment_norms.append(_extract_code_proj_weight_norm(state))

        legacy_rerun = SAVED_DIR / f"fusion_3_1_codewd1e-2_real_seed{s}" / "model_best.pth"
        legacy_sprint1 = SAVED_DIR / f"fusion_3_1_real_seed{s}" / "model_best.pth"
        if legacy_rerun.exists():
            src, label = legacy_rerun, "stage2_rerun"
        elif legacy_sprint1.exists():
            src, label = legacy_sprint1, "sprint1_checkpoint"
        else:
            return {
                "id": "H_S2_3_attractor_release_diagnostic",
                "family": "sanity_descriptive",
                "decision": "INCONCLUSIVE",
                "note": f"no legacy checkpoint for seed={s} ({legacy_rerun} / {legacy_sprint1})",
                "treatment_norms_per_seed": "",
                "legacy_norms_per_seed": "",
                "legacy_sources_per_seed": "",
            }
        state_l = torch.load(src, map_location="cpu", weights_only=True)
        legacy_norms.append(_extract_code_proj_weight_norm(state_l))
        legacy_sources.append(label)

    mean_t = float(np.mean(treatment_norms))
    mean_l = float(np.mean(legacy_norms))
    rule_ratio = bool(mean_t >= H_S2_3_RATIO_MIN * mean_l) if mean_l > 0 else True
    rule_t_abs = bool(mean_t >= H_S2_3_TREATMENT_MIN_ABS)
    rule_l_abs = bool(mean_l <= H_S2_3_LEGACY_MAX_ABS)
    all_pass = rule_ratio and rule_t_abs and rule_l_abs

    return {
        "id": "H_S2_3_attractor_release_diagnostic",
        "family": "sanity_descriptive",
        "treatment_norms_per_seed": ",".join(f"{n:.6e}" for n in treatment_norms),
        "legacy_norms_per_seed": ",".join(f"{n:.6e}" for n in legacy_norms),
        "legacy_sources_per_seed": ",".join(legacy_sources),
        "mean_treatment_norm": mean_t,
        "mean_legacy_norm": mean_l,
        "rule_ratio_ge_10x": rule_ratio,
        "rule_treatment_ge_1e-2": rule_t_abs,
        "rule_legacy_le_1e-3": rule_l_abs,
        "decision": "PASS" if all_pass else "NEGATIVE",
    }


def _evaluate_headline(
    h_s2_1: dict, h_s2_2: dict, h_s2_3: dict
) -> dict:
    """Cross-rule headline per pre-reg §6 (`configs/preregistration/fusion_wd_fix.yaml`)."""
    d1 = h_s2_1.get("decision", "INCONCLUSIVE")
    d2 = h_s2_2.get("decision", "INCONCLUSIVE")
    d3 = h_s2_3.get("decision", "INCONCLUSIVE")
    ci1_covers = bool(h_s2_1.get("bootstrap_ci_covers_zero", False))
    ci2_covers = bool(h_s2_2.get("bootstrap_ci_covers_zero", False))

    if d3 == "NEGATIVE":
        decision = "diagnostic_failure"
    elif ci1_covers or ci2_covers:
        decision = "inconclusive"
    elif d1 == "PASS" and d2 == "PASS" and d3 == "PASS":
        decision = "infrastructure_fix_unblocked"
    elif d1 == "PASS" and d2 == "NEGATIVE" and d3 == "PASS":
        decision = "signal_but_no_uplift"
    elif d1 == "NEGATIVE" and d2 == "NEGATIVE" and d3 == "PASS":
        decision = "negative_persists"
    else:
        decision = "inconclusive"

    return {
        "id": "headline_decision",
        "h_s2_1_decision": d1,
        "h_s2_2_decision": d2,
        "h_s2_3_decision": d3,
        "ci1_covers_zero": ci1_covers,
        "ci2_covers_zero": ci2_covers,
        "headline_decision": decision,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--n-bootstrap", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=42)
    p.add_argument("--out-csv", type=Path, default=RESULTS_DIR / "stats_fusion_wd_fix.csv")
    p.add_argument(
        "--decisions-csv",
        type=Path,
        default=RESULTS_DIR / "fusion_wd_fix_decisions.csv",
    )
    args = p.parse_args(argv)

    comparisons = [
        Comparison(
            cmp_id="H_S2_1_fusion_real_vs_permuted_codewd0",
            block="WD_FIX",
            treatment_template="fusion_3_1_codewd0_real_seed{seed}",
            baseline_template="fusion_3_1_codewd0_permuted_seed{seed}",
            delta_threshold=0.003,
            n_min=5000,
            direction="greater",
        ),
        Comparison(
            cmp_id="H_S2_2_fusion_real_vs_sasrec_id_baseline",
            block="WD_FIX",
            treatment_template="fusion_3_1_codewd0_real_seed{seed}",
            baseline_template="sasrec_id_seed{seed}",
            delta_threshold=0.003,
            n_min=5000,
            direction="greater",
        ),
    ]

    rows: list[dict] = []
    for cmp in comparisons:
        rec = _compute_one(
            cmp,
            list(args.seeds),
            n_bootstrap=int(args.n_bootstrap),
            bootstrap_seed=int(args.bootstrap_seed),
        )
        rows.append(rec)

    p_raws_local = np.array(
        [r.get("p_raw", float("nan")) for r in rows], dtype=np.float64
    )
    valid_mask = ~np.isnan(p_raws_local)
    p_adj_local = np.full_like(p_raws_local, float("nan"))
    if valid_mask.any():
        p_adj_local[valid_mask] = holm_pvalues(p_raws_local[valid_mask])
    p_adj_cum = np.full_like(p_raws_local, float("nan"))
    if valid_mask.any():
        p_adj_cum[valid_mask] = np.minimum(
            p_raws_local[valid_mask] * PRIMARY_FAMILY_SIZE_CUMULATIVE, 1.0
        )

    out_rows: list[dict] = []
    decision_rows: list[dict] = []
    for cmp, rec, pa_local, pa_cum in zip(
        comparisons, rows, p_adj_local, p_adj_cum, strict=True
    ):
        if "p_raw" not in rec:
            row = {
                **rec,
                "p_adj_holm2": float("nan"),
                "p_adj_prereg42_bonferroni": float("nan"),
                "decision": "INCONCLUSIVE",
            }
            out_rows.append(row)
            decision_rows.append({
                "id": cmp.cmp_id,
                "block": cmp.block,
                "decision": "INCONCLUSIVE",
                "note": rec.get("note", ""),
            })
            continue
        status = _decide_status(
            direction=cmp.direction,
            mean_delta=rec["mean_delta_ndcg10"],
            p_adj=float(pa_local) if not np.isnan(pa_local) else 1.0,
            sign_consistent=rec["sign_consistent"],
            delta_threshold=cmp.delta_threshold,
            n_paired=rec["n_paired_users"],
            n_min=cmp.n_min,
        )
        row = {
            **rec,
            "p_adj_holm2": float(pa_local),
            "p_adj_prereg42_bonferroni": float(pa_cum),
            "decision": status,
        }
        out_rows.append(row)
        decision_rows.append({
            "id": cmp.cmp_id,
            "block": cmp.block,
            "mean_delta": rec["mean_delta_ndcg10"],
            "p_raw": rec["p_raw"],
            "p_adj_holm2": float(pa_local),
            "n_paired": rec["n_paired_users"],
            "sign_consistent": rec["sign_consistent"],
            "bootstrap_ci_lo": rec.get("bootstrap_ci_lo", float("nan")),
            "bootstrap_ci_hi": rec.get("bootstrap_ci_hi", float("nan")),
            "decision": status,
        })

    h_s2_3 = _evaluate_h_s2_3_attractor_release(list(args.seeds))
    out_rows.append({
        "id": h_s2_3["id"],
        "block": "WD_FIX_SANITY",
        "family": h_s2_3.get("family", "sanity_descriptive"),
        "decision": h_s2_3["decision"],
        "treatment_norms_per_seed": h_s2_3.get("treatment_norms_per_seed", ""),
        "legacy_norms_per_seed": h_s2_3.get("legacy_norms_per_seed", ""),
        "legacy_sources_per_seed": h_s2_3.get("legacy_sources_per_seed", ""),
        "mean_treatment_norm": h_s2_3.get("mean_treatment_norm", float("nan")),
        "mean_legacy_norm": h_s2_3.get("mean_legacy_norm", float("nan")),
        "rule_ratio_ge_10x": h_s2_3.get("rule_ratio_ge_10x", False),
        "rule_treatment_ge_1e-2": h_s2_3.get("rule_treatment_ge_1e-2", False),
        "rule_legacy_le_1e-3": h_s2_3.get("rule_legacy_le_1e-3", False),
    })
    decision_rows.append({
        "id": h_s2_3["id"],
        "block": "WD_FIX_SANITY",
        "mean_treatment_norm": h_s2_3.get("mean_treatment_norm", float("nan")),
        "mean_legacy_norm": h_s2_3.get("mean_legacy_norm", float("nan")),
        "decision": h_s2_3["decision"],
    })

    headline = _evaluate_headline(
        out_rows[0] if len(out_rows) > 0 else {},
        out_rows[1] if len(out_rows) > 1 else {},
        h_s2_3,
    )
    decision_rows.append(headline)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows).to_csv(args.out_csv, index=False)
    pd.DataFrame(decision_rows).to_csv(args.decisions_csv, index=False)
    logger.info("wrote %s and %s", args.out_csv, args.decisions_csv)
    print(pd.DataFrame(decision_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
