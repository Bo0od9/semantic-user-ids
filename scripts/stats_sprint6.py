"""Multi-seed paired Wilcoxon statistics: prefix n-grams and adaptive depth."""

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
from src.stats.paired import paired_family_report  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)



PRIMARY_FAMILY_SIZE_LOCAL = 10
PRIMARY_FAMILY_SIZE_CUMULATIVE = 32
ALPHA = 0.05


@dataclass(frozen=True)
class Comparison:
    cmp_id: str
    block: str
    treatment_run_template: str
    baseline_run_template: str
    delta_threshold: float
    n_min: int
    source: str = "npz"


PRIMARY_COMPARISONS: list[Comparison] = [
    Comparison(
        "H9a_catboost_prefix_vs_raw", "C",
        "catboost_compat_compat_strong_prefix_compat_real_seed{seed}",
        "catboost_compat_compat_strong_compat_real_seed{seed}",
        delta_threshold=0.005, n_min=1500,
    ),
    Comparison(
        "H9b_catboost_prefix_vs_permuted", "C",
        "catboost_compat_compat_strong_prefix_compat_real_seed{seed}",
        "catboost_compat_compat_strong_prefix_prefix_permuted_user_seed{seed}",
        delta_threshold=0.005, n_min=1500,
    ),
    Comparison(
        "H10a_codemf_prefix_vs_raw", "C",
        "codemf_hsk_prefix_tokens_real_seed{seed}",
        "codemf_hsk_learnable_seed{seed}",
        delta_threshold=0.003, n_min=5000,
        source="parquet_weak",
    ),
    Comparison(
        "H10b_codemf_prefix_vs_permuted", "C",
        "codemf_hsk_prefix_tokens_real_seed{seed}",
        "codemf_hsk_prefix_tokens_permuted_uidstable_seed{seed}",
        delta_threshold=0.005, n_min=5000,
        source="parquet_weak",
    ),
    Comparison(
        "H10c_bprmf_prefix_vs_raw", "C",
        "weak_bprmf_prefix_tokens_real_seed{seed}",
        "weak_bprmf_learnable_real_seed{seed}",
        delta_threshold=0.003, n_min=5000,
        source="parquet_weak",
    ),
    Comparison(
        "H11a_catboost_adaptive_vs_fixed", "D",
        "catboost_compat_compat_adaptive_compat_real_seed{seed}",
        "catboost_compat_compat_strong_compat_real_seed{seed}",
        delta_threshold=0.005, n_min=1500,
    ),
    Comparison(
        "H11b_catboost_adaptive_vs_permuted", "D",
        "catboost_compat_compat_adaptive_compat_real_seed{seed}",
        "catboost_compat_compat_adaptive_prefix_permuted_user_seed{seed}",
        delta_threshold=0.005, n_min=1500,
    ),
    Comparison(
        "H11c_hsk_retrieval_adaptive_vs_fixed", "D",
        "adaptive_prefix_real_seed{seed}",
        "hskmeans_distinct_real_seed{seed}_prefix3",
        delta_threshold=0.003, n_min=5000,
        source="parquet_retrieval",
    ),
    Comparison(
        "H12a_sasrec_gated_prefix_vs_id_baseline", "E",
        "weak_sasrec_gated_prefix_real_seed{seed}",
        "sasrec_id_seed{seed}",
        delta_threshold=0.003, n_min=5000,
        source="parquet_weak",
    ),
    Comparison(
        "H12b_sasrec_gated_prefix_vs_permuted", "E",
        "weak_sasrec_gated_prefix_real_seed{seed}",
        "weak_sasrec_gated_prefix_permuted_uidstable_seed{seed}",
        delta_threshold=0.005, n_min=5000,
        source="parquet_weak",
    ),
]




def _load_per_user_at10_npz(d: Path) -> tuple[np.ndarray, np.ndarray] | None:
    p = d / "per_user_at10.npz"
    if not p.exists():
        return None
    z = np.load(p)
    user_ids = z["user_ids"].astype(np.int64)
    ndcg = z["ndcg"].astype(np.float64)
    order = np.argsort(user_ids, kind="stable")
    return user_ids[order], ndcg[order]


def _load_retrieval_parquet(
    run_template: str, seed: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load per-user NDCG@10 from research/hskmeans/saved/<run>/per_user.parquet."""
    base = REPO_ROOT / "research" / "hskmeans" / "saved"
    if "_prefix3" not in run_template:
        run = run_template.format(seed=seed)
        p = base / run / "per_user.parquet"
        if not p.exists():
            return None
        df = pd.read_parquet(p)
        if "ndcg@10" not in df.columns:
            return None
        uids = df["uid"].to_numpy().astype(np.int64)
        ndcg = df["ndcg@10"].to_numpy().astype(np.float64)
        order = np.argsort(uids, kind="stable")
        return uids[order], ndcg[order]
    bare = run_template.replace("_prefix3", "").format(seed=seed)
    p = base / bare / "per_user.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    method_col = "method" if "method" in df.columns else None
    if method_col is None:
        return None
    sub = df[df[method_col].astype(str).str.contains("prefix3")]
    if sub.empty:
        return None
    uids = sub["uid"].to_numpy().astype(np.int64)
    ndcg = sub["ndcg@10"].to_numpy().astype(np.float64)
    order = np.argsort(uids, kind="stable")
    return uids[order], ndcg[order]


def _load_weak_parquet(
    run_template: str, seed: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read per-user.parquet from weak/codemf/SASRec runs (test split, ndcg col)."""
    p = SAVED_DIR / run_template.format(seed=seed) / "per_user.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if "split" in df.columns:
        df = df[df["split"] == "test"]
    if df.empty or "ndcg" not in df.columns:
        return None
    uids = df["uid"].to_numpy().astype(np.int64)
    ndcg = df["ndcg"].to_numpy().astype(np.float64)
    order = np.argsort(uids, kind="stable")
    return uids[order], ndcg[order]


def _collect(
    cmp: Comparison, seeds: list[int], which: str
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Return per-seed (uids, ndcg) arrays or None if any seed is missing."""
    template = cmp.treatment_run_template if which == "treatment" else cmp.baseline_run_template
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for s in seeds:
        if cmp.source == "npz":
            d = SAVED_DIR / template.format(seed=s)
            data = _load_per_user_at10_npz(d)
        elif cmp.source == "parquet_retrieval":
            data = _load_retrieval_parquet(template, s)
        elif cmp.source == "parquet_weak":
            data = _load_weak_parquet(template, s)
        else:
            raise ValueError(f"Unknown source {cmp.source!r}")
        if data is None:
            return None
        out.append(data)
    return out


def _mean_across_seeds(
    seed_per_user: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    if not seed_per_user:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    common = set(seed_per_user[0][0].tolist())
    for uids, _ in seed_per_user[1:]:
        common &= set(uids.tolist())
    common_arr = np.array(sorted(common), dtype=np.int64)
    if common_arr.size == 0:
        return common_arr, np.array([], dtype=np.float64)
    means = np.zeros(common_arr.size, dtype=np.float64)
    for uids, ndcg in seed_per_user:
        idx = np.searchsorted(uids, common_arr)
        means += ndcg[idx]
    means /= float(len(seed_per_user))
    return common_arr, means


def _per_seed_sign(
    a_per_seed: list[tuple[np.ndarray, np.ndarray]],
    b_per_seed: list[tuple[np.ndarray, np.ndarray]],
    seeds: list[int],
) -> dict[int, int]:
    sc: dict[int, int] = {}
    for s, (uids_a, a), (uids_b, b) in zip(seeds, a_per_seed, b_per_seed, strict=True):
        common = np.intersect1d(uids_a, uids_b)
        ai = np.searchsorted(uids_a, common)
        bi = np.searchsorted(uids_b, common)
        d = a[ai] - b[bi]
        sc[s] = int(np.sign(d.mean())) if d.size else 0
    return sc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--out-csv", type=Path,
        default=RESULTS_DIR / "stats_sprint6.csv",
    )
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument(
        "--allow-missing", action="store_true",
        help=(
            "Mark hypotheses with missing input runs as INCONCLUSIVE "
            "instead of failing. Useful while Phase 3 is in progress."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = sorted(int(s) for s in args.seeds)

    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    sign_consistency: dict[str, dict[int, int]] = {}
    per_test_n_paired: dict[str, int] = {}
    per_test_n_min: dict[str, int] = {}
    per_test_block: dict[str, str] = {}
    per_test_delta_threshold: dict[str, float] = {}
    missing: list[str] = []

    for cmp in PRIMARY_COMPARISONS:
        a = _collect(cmp, seeds, "treatment")
        b = _collect(cmp, seeds, "baseline")
        if a is None or b is None:
            missing.append(cmp.cmp_id)
            if not args.allow_missing:
                logger.warning(
                    "missing inputs for %s — re-run with --allow-missing to "
                    "still emit a CSV row (status INCONCLUSIVE).",
                    cmp.cmp_id,
                )
            triples.append(
                (cmp.cmp_id, np.array([np.nan]), np.array([np.nan]))
            )
            sign_consistency[cmp.cmp_id] = {}
            per_test_n_paired[cmp.cmp_id] = 0
            per_test_block[cmp.cmp_id] = cmp.block
            per_test_n_min[cmp.cmp_id] = cmp.n_min
            per_test_delta_threshold[cmp.cmp_id] = cmp.delta_threshold
            continue

        sign_consistency[cmp.cmp_id] = _per_seed_sign(a, b, seeds)
        u_a, mean_a = _mean_across_seeds(a)
        u_b, mean_b = _mean_across_seeds(b)
        common = np.intersect1d(u_a, u_b)
        ai = np.searchsorted(u_a, common)
        bi = np.searchsorted(u_b, common)
        triples.append((cmp.cmp_id, mean_a[ai], mean_b[bi]))
        per_test_n_paired[cmp.cmp_id] = int(common.size)
        per_test_block[cmp.cmp_id] = cmp.block
        per_test_n_min[cmp.cmp_id] = cmp.n_min
        per_test_delta_threshold[cmp.cmp_id] = cmp.delta_threshold

    real_triples = [
        (n, a, b) for (n, a, b) in triples if not np.isnan(a).all()
    ]
    if real_triples:
        df_local = paired_family_report(
            real_triples,
            alpha=float(args.alpha),
            correction="holm",
            n_bootstrap=int(args.n_bootstrap),
            seed=0,
            alternative="two-sided",
        )
    else:
        df_local = pd.DataFrame(
            {
                "name": [],
                "p_raw": [],
                "p_adj": [],
                "reject": [],
                "mean_delta": [],
                "median_delta": [],
                "fraction_improved": [],
                "cohen_dz": [],
                "ci_lo": [],
                "ci_hi": [],
                "n_paired": [],
            }
        )
    df_local["correction_family"] = "sprint6_local_n10"

    name_to_row = {row["name"]: row.to_dict() for _, row in df_local.iterrows()}
    rows: list[dict[str, object]] = []
    for cmp in PRIMARY_COMPARISONS:
        if cmp.cmp_id in name_to_row:
            rows.append(name_to_row[cmp.cmp_id])
        else:
            rows.append(
                {
                    "name": cmp.cmp_id,
                    "p_raw": float("nan"),
                    "p_adj": float("nan"),
                    "reject": False,
                    "mean_delta": float("nan"),
                    "median_delta": float("nan"),
                    "fraction_improved": float("nan"),
                    "cohen_dz": float("nan"),
                    "ci_lo": float("nan"),
                    "ci_hi": float("nan"),
                    "n_paired": 0,
                    "correction_family": "sprint6_local_n10",
                }
            )
    df_full = pd.DataFrame(rows)

    raw = [
        (1.0 if pd.isna(p) else float(p))
        for p in df_full["p_raw"].tolist()
    ]
    holm_n32 = holm_pvalues(
        raw + [1.0] * (PRIMARY_FAMILY_SIZE_CUMULATIVE - len(raw))
    )
    df_full["p_adj_prereg32"] = [min(1.0, holm_n32[i]) for i in range(len(raw))]
    df_full["reject_prereg32"] = df_full["p_adj_prereg32"] < float(args.alpha)

    decisions_local: list[str] = []
    decisions_cum: list[str] = []
    for _, row in df_full.iterrows():
        name = str(row["name"])
        sc = sign_consistency.get(name, {})
        signs = list(sc.values())
        sign_ok = bool(signs and all(s > 0 for s in signs))
        delta_thresh = per_test_delta_threshold.get(name, 0.005)
        delta_ok = (
            False if pd.isna(row["mean_delta"])
            else bool(float(row["mean_delta"]) >= delta_thresh)
        )
        n_paired = per_test_n_paired.get(name, 0)
        n_ok = bool(n_paired >= per_test_n_min.get(name, 0))
        p_ok_local = bool(row.get("reject", False))
        p_ok_cum = bool(row.get("reject_prereg32", False))
        if not n_ok:
            decisions_local.append("INCONCLUSIVE")
            decisions_cum.append("INCONCLUSIVE")
        else:
            decisions_local.append(
                "PASS" if (delta_ok and sign_ok and p_ok_local) else "NEGATIVE"
            )
            decisions_cum.append(
                "PASS" if (delta_ok and sign_ok and p_ok_cum) else "NEGATIVE"
            )
    df_full["decision_local"] = decisions_local
    df_full["decision_prereg32"] = decisions_cum
    df_full["block"] = [per_test_block.get(n, "") for n in df_full["name"]]
    df_full["delta_threshold"] = [
        per_test_delta_threshold.get(n, 0.005) for n in df_full["name"]
    ]
    df_full["n_paired"] = [per_test_n_paired.get(n, 0) for n in df_full["name"]]
    df_full["n_min"] = [per_test_n_min.get(n, 0) for n in df_full["name"]]
    df_full["sign_seeds"] = [
        ",".join(f"{s}:{sign_consistency.get(n, {}).get(s, 0):+d}" for s in seeds)
        for n in df_full["name"]
    ]

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_full.to_csv(out_csv, index=False)
    logger.info("stats → %s (%d rows)", out_csv, df_full.shape[0])
    if missing:
        logger.warning(
            "missing inputs → INCONCLUSIVE for: %s",
            ", ".join(missing),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
