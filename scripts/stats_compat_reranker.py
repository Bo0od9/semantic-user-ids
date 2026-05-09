"""Multi-seed paired Wilcoxon statistics for the compatibility reranker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.stats.multitest import holm_pvalues  # noqa: E402
from src.stats.paired import paired_family_report  # noqa: E402


PRIMARY_COMPARISONS: list[tuple[str, str, str]] = [
    ("H1_compat_reranker__real_vs_stats_only", "compat_real", "stats_only"),
    ("H1_compat_reranker__real_vs_permuted_user", "compat_real", "compat_permuted_user"),
    ("H1_compat_reranker__real_vs_permuted_item", "compat_real", "compat_permuted_item"),
    ("H3_substrate_matters__real_vs_random_hash", "compat_real", "compat_random_hash_item"),
]

EXPLORATORY_COMPARISONS: list[tuple[str, str, str]] = [
    (
        "H3_substrate_user_side__real_vs_random_hash_user",
        "compat_real",
        "compat_random_hash_user",
    ),
]


def _load_per_user_at10(d: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(user_ids, ndcg)`` from ``per_user_at10.npz``."""
    z = np.load(d / "per_user_at10.npz")
    user_ids = z["user_ids"].astype(np.int64)
    ndcg = z["ndcg"].astype(np.float64)
    order = np.argsort(user_ids, kind="stable")
    return user_ids[order], ndcg[order]


def _mean_across_seeds(
    seed_per_user: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce per-seed (uids, ndcg) into a single (uids_common, mean_ndcg)."""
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


def _collect_variant(
    *,
    feature_preset: str,
    variant: str,
    seeds: list[int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load per-user NDCG@10 for one (preset, variant) across seeds."""
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for s in seeds:
        if variant == "stats_only":
            d = SAVED_DIR / f"catboost_compat_stats_only_seed{s}"
        else:
            d = SAVED_DIR / f"catboost_compat_{feature_preset}_{variant}_seed{s}"
        if not (d / "per_user_at10.npz").exists():
            raise FileNotFoundError(f"missing per_user_at10.npz: {d}")
        out.append(_load_per_user_at10(d))
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--feature-preset", type=str, default="compat_strong",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--out-csv",
        type=Path,
        default=RESULTS_DIR / "stats_semantic_compat_reranker.csv",
    )
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument(
        "--prereg-family-size", type=int, default=6,
        help="Pre-reg family size for the wider-correction view. Default 6.",
    )
    p.add_argument(
        "--include-exploratory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Append rows from EXPLORATORY_COMPARISONS (e.g. user-side H3 mirror) "
            "with their own Holm correction. Default True. Pass --no-include-exploratory "
            "to emit only the 4 primary rows."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = sorted(int(s) for s in args.seeds)

    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    sign_consistency: dict[str, dict[int, int]] = {}
    for cmp_id, treatment, baseline in PRIMARY_COMPARISONS:
        per_seed_a = _collect_variant(
            feature_preset=args.feature_preset, variant=treatment, seeds=seeds
        )
        per_seed_b = _collect_variant(
            feature_preset=args.feature_preset, variant=baseline, seeds=seeds
        )
        sc: dict[int, int] = {}
        for s, (uids_a, a), (uids_b, b) in zip(seeds, per_seed_a, per_seed_b, strict=True):
            common = np.intersect1d(uids_a, uids_b)
            ai = np.searchsorted(uids_a, common)
            bi = np.searchsorted(uids_b, common)
            d = a[ai] - b[bi]
            sc[s] = int(np.sign(d.mean())) if d.size else 0
        sign_consistency[cmp_id] = sc
        u_a, mean_a = _mean_across_seeds(per_seed_a)
        u_b, mean_b = _mean_across_seeds(per_seed_b)
        common = np.intersect1d(u_a, u_b)
        ai = np.searchsorted(u_a, common)
        bi = np.searchsorted(u_b, common)
        triples.append((cmp_id, mean_a[ai], mean_b[bi]))

    df_local = paired_family_report(
        triples,
        alpha=float(args.alpha),
        correction="holm",
        n_bootstrap=int(args.n_bootstrap),
        seed=0,
        alternative="two-sided",
    )
    df_local["correction_family"] = "sprint2_local_n4"

    raw = list(df_local["p_raw"])
    holm_n6 = holm_pvalues(raw + [1.0] * (int(args.prereg_family_size) - len(raw)))
    df_local["p_adj_prereg_n6"] = [
        min(1.0, holm_n6[i]) for i in range(len(raw))
    ]
    df_local["reject_prereg_n6"] = df_local["p_adj_prereg_n6"] < float(args.alpha)

    delta_thresholds = {
        "H1_compat_reranker__real_vs_stats_only": 0.005,
        "H1_compat_reranker__real_vs_permuted_user": 0.005,
        "H1_compat_reranker__real_vs_permuted_item": 0.005,
        "H3_substrate_matters__real_vs_random_hash": 0.003,
    }
    decision_rows: list[dict[str, object]] = []
    for _, row in df_local.iterrows():
        name = str(row["name"])
        sc = sign_consistency.get(name, {})
        signs = list(sc.values())
        sign_ok = bool(signs and all(s > 0 for s in signs))
        delta_ok = bool(float(row["mean_delta"]) >= delta_thresholds.get(name, 0.0))
        p_ok_local = bool(row["reject"])
        p_ok_prereg = bool(row["reject_prereg_n6"])
        decision_rows.append(
            {
                "name": name,
                "sign_seed42": sc.get(seeds[0], 0),
                "sign_seed43": sc.get(seeds[1], 0) if len(seeds) > 1 else 0,
                "sign_seed44": sc.get(seeds[2], 0) if len(seeds) > 2 else 0,
                "sign_consistent": sign_ok,
                "delta_threshold": delta_thresholds.get(name, 0.0),
                "delta_meets_threshold": delta_ok,
                "p_adj_local": float(row["p_adj"]),
                "reject_local_n4": p_ok_local,
                "p_adj_prereg_n6": float(row["p_adj_prereg_n6"]),
                "reject_prereg_n6": p_ok_prereg,
                "decision_local_pass": (sign_ok and delta_ok and p_ok_local),
                "decision_prereg_pass": (sign_ok and delta_ok and p_ok_prereg),
            }
        )
    df_decision = pd.DataFrame(decision_rows)

    df_out = df_local.merge(
        df_decision[
            [
                "name",
                "sign_seed42",
                "sign_seed43",
                "sign_seed44",
                "sign_consistent",
                "delta_threshold",
                "delta_meets_threshold",
                "decision_local_pass",
                "decision_prereg_pass",
            ]
        ],
        on="name",
    )
    df_out["family"] = "primary"

    if args.include_exploratory and EXPLORATORY_COMPARISONS:
        exp_triples: list[tuple[str, np.ndarray, np.ndarray]] = []
        exp_sign: dict[str, dict[int, int]] = {}
        for cmp_id, treatment, baseline in EXPLORATORY_COMPARISONS:
            try:
                per_seed_a = _collect_variant(
                    feature_preset=args.feature_preset, variant=treatment, seeds=seeds
                )
                per_seed_b = _collect_variant(
                    feature_preset=args.feature_preset, variant=baseline, seeds=seeds
                )
            except FileNotFoundError as e:
                print(f"Skipping exploratory '{cmp_id}': {e}")
                continue
            sc: dict[int, int] = {}
            for s, (uids_a, a), (uids_b, b) in zip(
                seeds, per_seed_a, per_seed_b, strict=True
            ):
                common = np.intersect1d(uids_a, uids_b)
                ai = np.searchsorted(uids_a, common)
                bi = np.searchsorted(uids_b, common)
                d = a[ai] - b[bi]
                sc[s] = int(np.sign(d.mean())) if d.size else 0
            exp_sign[cmp_id] = sc
            u_a, mean_a = _mean_across_seeds(per_seed_a)
            u_b, mean_b = _mean_across_seeds(per_seed_b)
            common = np.intersect1d(u_a, u_b)
            ai = np.searchsorted(u_a, common)
            bi = np.searchsorted(u_b, common)
            exp_triples.append((cmp_id, mean_a[ai], mean_b[bi]))

        if exp_triples:
            df_exp = paired_family_report(
                exp_triples,
                alpha=float(args.alpha),
                correction="holm",
                n_bootstrap=int(args.n_bootstrap),
                seed=0,
                alternative="two-sided",
            )
            df_exp["correction_family"] = (
                f"sprint2_exploratory_n{len(exp_triples)}"
            )
            df_exp["p_adj_prereg_n6"] = [float("nan")] * len(df_exp)
            df_exp["reject_prereg_n6"] = [False] * len(df_exp)
            exp_delta_thresholds = {
                "H3_substrate_user_side__real_vs_random_hash_user": 0.003,
            }
            exp_decision_rows: list[dict[str, object]] = []
            for _, row in df_exp.iterrows():
                name = str(row["name"])
                sc = exp_sign.get(name, {})
                signs = list(sc.values())
                sign_ok = bool(signs and all(s > 0 for s in signs))
                delta_ok = bool(
                    float(row["mean_delta"])
                    >= exp_delta_thresholds.get(name, 0.0)
                )
                exp_decision_rows.append(
                    {
                        "name": name,
                        "sign_seed42": sc.get(seeds[0], 0),
                        "sign_seed43": sc.get(seeds[1], 0) if len(seeds) > 1 else 0,
                        "sign_seed44": sc.get(seeds[2], 0) if len(seeds) > 2 else 0,
                        "sign_consistent": sign_ok,
                        "delta_threshold": exp_delta_thresholds.get(name, 0.0),
                        "delta_meets_threshold": delta_ok,
                        "decision_local_pass": (
                            sign_ok and delta_ok and bool(row["reject"])
                        ),
                        "decision_prereg_pass": False,
                    }
                )
            df_exp_dec = pd.DataFrame(exp_decision_rows)
            df_exp = df_exp.merge(df_exp_dec, on="name")
            df_exp["family"] = "exploratory_secondary"
            df_out = pd.concat([df_out, df_exp], ignore_index=True)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} ({len(df_out)} rows)")
    print()
    print(df_out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
