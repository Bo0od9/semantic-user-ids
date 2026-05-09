"""Paired Wilcoxon and bootstrap statistics for the fusion-mode variants."""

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


PRIMARY_FAMILY_SIZE_LOCAL = 4
PRIMARY_FAMILY_SIZE_CUMULATIVE = 46
ALPHA = 0.05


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


def _evaluate_headline(rows: list[dict]) -> dict:
    """Cross-rule headline per pre-reg §6 (`configs/preregistration/fusion_modes.yaml`)."""
    if len(rows) != 4:
        return {
            "id": "headline_decision",
            "headline_decision": "inconclusive",
            "note": f"expected 4 primary rows, got {len(rows)}",
        }

    decisions = [r.get("decision", "INCONCLUSIVE") for r in rows]
    ci_covers = [bool(r.get("bootstrap_ci_covers_zero", False)) for r in rows]
    film_1, film_2, gated_1, gated_2 = decisions

    film_winner = film_1 == "PASS" and film_2 == "PASS"
    gated_winner = gated_1 == "PASS" and gated_2 == "PASS"

    film_signal_no_uplift = film_1 == "PASS" and film_2 == "NEGATIVE"
    gated_signal_no_uplift = gated_1 == "PASS" and gated_2 == "NEGATIVE"

    all_negative = all(d == "NEGATIVE" for d in decisions)

    if any(ci_covers):
        decision = "inconclusive"
    elif film_winner or gated_winner:
        decision = "modes_winner_overturns_3_1"
    elif film_signal_no_uplift or gated_signal_no_uplift:
        decision = "modes_signal_no_uplift"
    elif all_negative:
        decision = "modes_negative_confirms_3_1"
    else:
        decision = "inconclusive"

    return {
        "id": "headline_decision",
        "h_s3_film_1_decision": film_1,
        "h_s3_film_2_decision": film_2,
        "h_s3_gated_1_decision": gated_1,
        "h_s3_gated_2_decision": gated_2,
        "any_ci_covers_zero": any(ci_covers),
        "film_winner": film_winner,
        "gated_winner": gated_winner,
        "headline_decision": decision,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--n-bootstrap", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=42)
    p.add_argument("--out-csv", type=Path, default=RESULTS_DIR / "stats_fusion_modes.csv")
    p.add_argument(
        "--decisions-csv",
        type=Path,
        default=RESULTS_DIR / "fusion_modes_decisions.csv",
    )
    args = p.parse_args(argv)

    comparisons = [
        Comparison(
            cmp_id="H_S3_film_1_real_vs_permuted",
            block="MODES_FILM",
            treatment_template="fusion_3_1_film_real_seed{seed}",
            baseline_template="fusion_3_1_film_permuted_seed{seed}",
            delta_threshold=0.003,
            n_min=5000,
            direction="greater",
        ),
        Comparison(
            cmp_id="H_S3_film_2_real_vs_sasrec_id",
            block="MODES_FILM",
            treatment_template="fusion_3_1_film_real_seed{seed}",
            baseline_template="sasrec_id_seed{seed}",
            delta_threshold=0.003,
            n_min=5000,
            direction="greater",
        ),
        Comparison(
            cmp_id="H_S3_gated_1_real_vs_permuted",
            block="MODES_GATED",
            treatment_template="fusion_3_1_gated_real_seed{seed}",
            baseline_template="fusion_3_1_gated_permuted_seed{seed}",
            delta_threshold=0.003,
            n_min=5000,
            direction="greater",
        ),
        Comparison(
            cmp_id="H_S3_gated_2_real_vs_sasrec_id",
            block="MODES_GATED",
            treatment_template="fusion_3_1_gated_real_seed{seed}",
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
                "p_adj_holm4": float("nan"),
                "p_adj_prereg46_bonferroni": float("nan"),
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
            "p_adj_holm4": float(pa_local),
            "p_adj_prereg46_bonferroni": float(pa_cum),
            "decision": status,
        }
        out_rows.append(row)
        decision_rows.append({
            "id": cmp.cmp_id,
            "block": cmp.block,
            "mean_delta": rec["mean_delta_ndcg10"],
            "p_raw": rec["p_raw"],
            "p_adj_holm4": float(pa_local),
            "n_paired": rec["n_paired_users"],
            "sign_consistent": rec["sign_consistent"],
            "bootstrap_ci_lo": rec.get("bootstrap_ci_lo", float("nan")),
            "bootstrap_ci_hi": rec.get("bootstrap_ci_hi", float("nan")),
            "decision": status,
        })

    headline = _evaluate_headline(out_rows)
    decision_rows.append(headline)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows).to_csv(args.out_csv, index=False)
    pd.DataFrame(decision_rows).to_csv(args.decisions_csv, index=False)
    logger.info("wrote %s and %s", args.out_csv, args.decisions_csv)
    print(pd.DataFrame(decision_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
