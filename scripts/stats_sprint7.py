"""Multi-seed paired Wilcoxon statistics for the code-structure analysis."""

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

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


PRIMARY_FAMILY_SIZE_LOCAL = 8
PRIMARY_FAMILY_SIZE_CUMULATIVE = 40
ALPHA = 0.05


def build_metadata_by_claim(best_flat_k: int) -> dict[str, dict[str, str]]:
    if best_flat_k == 1024:
        s71_budget = "leaf_cardinality_HSK_B16_8_8_vs_flat_K1024_matched_nominal"
    elif best_flat_k == 4096:
        s71_budget = (
            "leaf_cardinality_HSK_B16_8_8_vs_flat_K4096_"
            "higher_resolution_NOT_matched"
        )
    else:
        s71_budget = f"leaf_cardinality_HSK_B16_8_8_vs_flat_K{best_flat_k}"
    return {
        "H_S7_1_compat_hsk_vs_flat": dict(
            eval_protocol="P2",
            eval_users="1500",
            seen_policy="n/a",
            candidate_M="full_catalog",
            code_budget_type=s71_budget,
            uses_sasrec_score="false",
        ),
        "H_S7_2_compat_pq_vs_random": dict(
            eval_protocol="P2",
            eval_users="1500",
            seen_policy="n/a",
            candidate_M="full_catalog",
            code_budget_type="leaf_cardinality_PQ_M3K256_vs_random_hash_K4096",
            uses_sasrec_score="false",
        ),
        "H_S7_4_codemf_hsk_vs_flat": dict(
            eval_protocol="P5_within_P1_codemf_full_catalog",
            eval_users="8428",
            seen_policy="n/a",
            candidate_M="full_catalog",
            code_budget_type=(
                "trainable_params_plus_leaf_cardinality_"
                "HSK_B16_8_8_vs_flat_K4096"
            ),
            uses_sasrec_score="false",
        ),
        "H_S7_6_compat_level2_carries": dict(
            eval_protocol="P2",
            eval_users="1500",
            seen_policy="n/a",
            candidate_M="full_catalog",
            code_budget_type="level_mask_within_HSK_level2_vs_all_levels",
            uses_sasrec_score="false",
        ),
        "H_S7_7a_prefix2_vs_prefix1": dict(
            eval_protocol="P1_short_prefix_retrieval",
            eval_users="8428",
            seen_policy="exclude_seen",
            candidate_M="prefix_retrieval_n50",
            code_budget_type="prefix_depth_within_HSK_prefix2_vs_prefix1",
            uses_sasrec_score="false",
        ),
        "H_S7_7b_prefix3_vs_prefix2_saturates": dict(
            eval_protocol="P1_short_prefix_retrieval",
            eval_users="8428",
            seen_policy="exclude_seen",
            candidate_M="prefix_retrieval_n50",
            code_budget_type="prefix_depth_within_HSK_prefix3_vs_prefix2",
            uses_sasrec_score="false",
        ),
    }


@dataclass(frozen=True)
class Comparison:
    cmp_id: str
    block: str
    treatment_template: str
    baseline_template: str
    delta_threshold: float
    n_min: int
    source: str = "npz"
    direction: str = "greater"


def _load_per_user_npz(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load (uids, ndcg@10) from saved/<run>/per_user_at10.npz."""
    p = run_dir / "per_user_at10.npz"
    if not p.exists():
        raise FileNotFoundError(p)
    z = np.load(p)
    uids = z["user_ids"].astype(np.int64)
    ndcg = z["ndcg"].astype(np.float64)
    return uids, ndcg


def _load_per_user_parquet(run_dir: Path, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    """Load (uids, ndcg) from saved/<run>/per_user.parquet for given split."""
    p = run_dir / "per_user.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    import polars as pl
    df = pl.read_parquet(p).filter(pl.col("split") == split)
    ndcg_col = "ndcg" if "ndcg" in df.columns else "ndcg@10"
    return df["uid"].to_numpy().astype(np.int64), df[ndcg_col].to_numpy().astype(np.float64)


def _load_short_prefix_method(
    run_dir: Path, method: str, n: int = 50, split: str = "test"
) -> tuple[np.ndarray, np.ndarray]:
    """Load (uids, ndcg@10) for one (method, n, split) cell from a Sprint 7"""
    p = run_dir / "per_user.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    import polars as pl
    df = (
        pl.read_parquet(p)
        .filter((pl.col("split") == split) & (pl.col("method") == method) & (pl.col("n") == n))
    )
    return df["uid"].to_numpy().astype(np.int64), df["ndcg@10"].to_numpy().astype(np.float64)


def _aligned_pairs(
    treat: tuple[np.ndarray, np.ndarray], base: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect uids of (treat, base) within one seed."""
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
                "uid alignment failed: searchsorted positions do not match "
                "common_uid (this indicates a duplicate or missing uid bug)"
            )
        cols.append(diff[pos])
    return common_uid.astype(np.int64), np.column_stack(cols).astype(np.float64)


def _load_pair(
    cmp: Comparison, seed: int, source: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load aligned per-user vectors for (treatment, baseline) at one seed."""
    treat = SAVED_DIR / cmp.treatment_template.format(seed=seed)
    base = SAVED_DIR / cmp.baseline_template.format(seed=seed)
    if not treat.exists() or not base.exists():
        return None
    try:
        if source == "npz":
            t = _load_per_user_npz(treat)
            b = _load_per_user_npz(base)
        elif source == "parquet":
            t = _load_per_user_parquet(treat)
            b = _load_per_user_parquet(base)
        elif source.startswith("short_prefix:"):
            spec = source[len("short_prefix:"):]
            methods, n_str = spec.rsplit(":", 1)
            t_method, b_method = methods.split(",")
            n = int(n_str)
            t = _load_short_prefix_method(treat, t_method, n=n)
            b = _load_short_prefix_method(base, b_method, n=n)
        else:
            return None
    except FileNotFoundError:
        return None
    return _aligned_pairs(t, b)


def _wilcoxon_paired(t: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank → (p_value, effect_size)."""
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


def _compute_one(cmp: Comparison, seeds: list[int]) -> dict:
    per_seed: list[tuple[np.ndarray, np.ndarray]] = []
    per_seed_signs: list[float] = []
    for s in seeds:
        pair = _load_pair(cmp, s, cmp.source)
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
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--best-flat-k",
        type=int,
        default=4096,
        help=(
            "K* for H_S7_1 baseline. Defaults to 4096 (higher-resolution "
            "historical flat baseline; NOT strict matched-budget — observed "
            "user leaf cardinality of HSK [16,8,8] ≈ 575 < 1024 nominal). "
            "Use K=1024 for closest-nominal-leaf-capacity matched comparison. "
            "Full K-sweep is in the capacity sweep (Block D, see "
            "docs/flat_pq_hierarchy_findings_final.md)."
        ),
    )
    p.add_argument("--out-csv", type=Path, default=RESULTS_DIR / "stats_sprint7.csv")
    p.add_argument(
        "--decisions-csv", type=Path, default=RESULTS_DIR / "sprint7_decisions.csv"
    )
    args = p.parse_args(argv)

    K = int(args.best_flat_k)
    comparisons = [
        Comparison(
            "H_S7_1_compat_hsk_vs_flat", "H4",
            treatment_template="catboost_compat_compat_strong_compat_real_seed{seed}",
            baseline_template=(
                f"catboost_compat_compat_flat_strong_compat_real__substrate_flat_K{K}_seed{{seed}}"
            ),
            delta_threshold=0.005, n_min=1500, direction="greater",
        ),
        Comparison(
            "H_S7_2_compat_pq_vs_random", "H4",
            treatment_template=(
                "catboost_compat_compat_pq_strong_compat_real__substrate_pq_M3K256_seed{seed}"
            ),
            baseline_template=(
                "catboost_compat_compat_pq_strong_compat_random_hash_user__substrate_pq_M3K256_seed{seed}"
            ),
            delta_threshold=0.003, n_min=1500, direction="greater",
        ),
        Comparison(
            "H_S7_4_codemf_hsk_vs_flat", "H4",
            treatment_template="codemf_hsk_learnable_seed{seed}",
            baseline_template="codemf_flat_kmeans_K4096_seed{seed}",
            delta_threshold=0.003, n_min=5000, direction="greater",
            source="parquet",
        ),
        Comparison(
            "H_S7_6_compat_level2_carries", "H2",
            treatment_template="catboost_compat_compat_strong_level2_compat_real_seed{seed}",
            baseline_template="catboost_compat_compat_strong_compat_real_seed{seed}",
            delta_threshold=0.005, n_min=1500, direction="within",
        ),
        Comparison(
            "H_S7_7a_prefix2_vs_prefix1", "H2",
            treatment_template="short_prefix_retrieval/seed{seed}",
            baseline_template="short_prefix_retrieval/seed{seed}",
            delta_threshold=0.003, n_min=5000, direction="greater",
            source="short_prefix:hsk_prefix2_distinct,hsk_prefix1_distinct:50",
        ),
        Comparison(
            "H_S7_7b_prefix3_vs_prefix2_saturates", "H2",
            treatment_template="short_prefix_retrieval/seed{seed}",
            baseline_template="short_prefix_retrieval/seed{seed}",
            delta_threshold=0.003, n_min=5000, direction="within",
            source="short_prefix:hsk_prefix3_distinct,hsk_prefix2_distinct:50",
        ),
    ]

    rows: list[dict] = []
    for cmp in comparisons:
        rec = _compute_one(cmp, list(args.seeds))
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
            p_raws_local[valid_mask] * PRIMARY_FAMILY_SIZE_CUMULATIVE,
            1.0,
        )

    metadata_by_claim = build_metadata_by_claim(K)
    out_rows: list[dict] = []
    decision_rows: list[dict] = []
    for cmp, rec, pa_local, pa_cum in zip(comparisons, rows, p_adj_local, p_adj_cum, strict=True):
        try:
            meta = metadata_by_claim[cmp.cmp_id]
        except KeyError as exc:
            raise KeyError(
                f"missing protocol metadata for comparison {cmp.cmp_id!r}; "
                "add it to build_metadata_by_claim() (fix_instruction.md Часть 8)"
            ) from exc
        if "p_raw" not in rec:
            row = {
                **rec,
                "p_adj_holm8": float("nan"),
                "p_adj_prereg40_bonferroni": float("nan"),
                "decision": "INCONCLUSIVE",
                **meta,
            }
            out_rows.append(row)
            decision_rows.append({
                "id": cmp.cmp_id, "block": cmp.block, "decision": "INCONCLUSIVE",
                "note": rec.get("note", ""),
                **meta,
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
            "p_adj_holm8": float(pa_local),
            "p_adj_prereg40_bonferroni": float(pa_cum),
            "decision": status,
            **meta,
        }
        out_rows.append(row)
        decision_rows.append({
            "id": cmp.cmp_id,
            "block": cmp.block,
            "mean_delta": rec["mean_delta_ndcg10"],
            "p_raw": rec["p_raw"],
            "p_adj_holm8": float(pa_local),
            "n_paired": rec["n_paired_users"],
            "sign_consistent": rec["sign_consistent"],
            "decision": status,
            **meta,
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows).to_csv(args.out_csv, index=False)
    pd.DataFrame(decision_rows).to_csv(args.decisions_csv, index=False)
    logger.info("wrote %s and %s", args.out_csv, args.decisions_csv)
    print(pd.DataFrame(decision_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
