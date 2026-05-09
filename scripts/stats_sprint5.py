"""Multi-seed paired Wilcoxon statistics: graph substrate vs content."""

from __future__ import annotations

import argparse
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



PRIMARY_FAMILY_SIZE_LOCAL = 6
PRIMARY_FAMILY_SIZE_CUMULATIVE = 22
DELTA_THRESHOLD = 0.005
ALPHA = 0.05


@dataclass(frozen=True)
class _Comparison:
    cmp_id: str
    test_kind: str
    treatment_substrate: str
    baseline_substrate: str
    n_min: int


PRIMARY_COMPARISONS: list[_Comparison] = [
    _Comparison(
        "H6a_n2v_substrate_vs_content_reranker",
        "reranker", "n2v", "content", n_min=1500,
    ),
    _Comparison(
        "H6b_louvain_substrate_vs_content_reranker",
        "reranker", "louvain", "content", n_min=1500,
    ),
    _Comparison(
        "H7a_n2v_signal_above_stats_only",
        "reranker_vs_stats_only", "n2v", "n2v", n_min=1500,
    ),
    _Comparison(
        "H7b_louvain_signal_above_stats_only",
        "reranker_vs_stats_only", "louvain", "louvain", n_min=1500,
    ),
    _Comparison(
        "H8a_n2v_candgen_vs_content_at_M1000",
        "candgen", "n2v", "content", n_min=5000,
    ),
    _Comparison(
        "H8b_louvain_candgen_vs_content_at_M1000",
        "candgen", "louvain", "content", n_min=5000,
    ),
]




def _reranker_run_name(
    *, preset: str, variant: str, substrate: str, seed: int,
) -> str:
    """Compose the catboost_compat_* run name for a substrate cell."""
    suffix = f"__substrate_{substrate}" if substrate != "content" else ""
    if variant == "stats_only":
        return f"catboost_compat_stats_only{suffix}_seed{seed}"
    return f"catboost_compat_{preset}_{variant}{suffix}_seed{seed}"


def _load_per_user_at10(d: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(d / "per_user_at10.npz")
    user_ids = z["user_ids"].astype(np.int64)
    ndcg = z["ndcg"].astype(np.float64)
    order = np.argsort(user_ids, kind="stable")
    return user_ids[order], ndcg[order]


def _collect_reranker(
    *, preset: str, variant: str, substrate: str, seeds: list[int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for s in seeds:
        run = _reranker_run_name(preset=preset, variant=variant,
                                 substrate=substrate, seed=s)
        d = SAVED_DIR / run
        if not (d / "per_user_at10.npz").exists():
            raise FileNotFoundError(f"missing per_user_at10.npz: {d}")
        out.append(_load_per_user_at10(d))
    return out


def _candgen_subdir(substrate: str) -> str:
    return {
        "content": "efficiency_frontier",
        "n2v": "efficiency_frontier_n2v",
        "louvain": "efficiency_frontier_louvain",
    }[substrate]


def _collect_candgen(
    *,
    substrate: str,
    seeds: list[int],
    M: int,
    generator: str = "compat_prefix_pop_real",
    split: str = "test",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Read per-user.parquet and pull (uid, rerank_ndcg@10) at given M."""
    subdir = _candgen_subdir(substrate)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for s in seeds:
        path = SAVED_DIR / subdir / f"seed{s}" / "per_user.parquet"
        if not path.exists():
            raise FileNotFoundError(f"missing per_user.parquet: {path}")
        df = pd.read_parquet(path)
        df = df[(df["split"] == split) & (df["M"] == int(M))
                & (df["generator"] == generator)]
        if df.empty:
            raise RuntimeError(
                f"no rows for substrate={substrate} M={M} gen={generator} split={split} seed={s}"
            )
        ndcg_col = "ndcg@10" if "ndcg@10" in df.columns else "rerank_ndcg@10"
        uids = df["uid"].to_numpy().astype(np.int64)
        ndcg = df[ndcg_col].to_numpy().astype(np.float64)
        order = np.argsort(uids, kind="stable")
        out.append((uids[order], ndcg[order]))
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
    p.add_argument("--feature-preset", type=str, default="compat_strong")
    p.add_argument("--candgen-M", type=int, default=1000,
                   help="M for H8 candidate-generator comparison.")
    p.add_argument("--candgen-generator", type=str, default="compat_prefix_pop_real",
                   help="Candidate generator name in efficiency_frontier per_user.parquet.")
    p.add_argument(
        "--out-csv", type=Path,
        default=RESULTS_DIR / "stats_sprint5.csv",
    )
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = sorted(int(s) for s in args.seeds)

    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    sign_consistency: dict[str, dict[int, int]] = {}
    per_test_n_paired: dict[str, int] = {}
    per_test_kind: dict[str, str] = {}
    per_test_n_min: dict[str, int] = {}

    for cmp in PRIMARY_COMPARISONS:
        if cmp.test_kind == "reranker":
            a_per_seed = _collect_reranker(
                preset=args.feature_preset, variant="compat_real",
                substrate=cmp.treatment_substrate, seeds=seeds,
            )
            b_per_seed = _collect_reranker(
                preset=args.feature_preset, variant="compat_real",
                substrate=cmp.baseline_substrate, seeds=seeds,
            )
        elif cmp.test_kind == "reranker_vs_stats_only":
            a_per_seed = _collect_reranker(
                preset=args.feature_preset, variant="compat_real",
                substrate=cmp.treatment_substrate, seeds=seeds,
            )
            b_per_seed = _collect_reranker(
                preset=args.feature_preset, variant="stats_only",
                substrate=cmp.baseline_substrate, seeds=seeds,
            )
        elif cmp.test_kind == "candgen":
            a_per_seed = _collect_candgen(
                substrate=cmp.treatment_substrate, seeds=seeds,
                M=int(args.candgen_M), generator=args.candgen_generator,
            )
            b_per_seed = _collect_candgen(
                substrate=cmp.baseline_substrate, seeds=seeds,
                M=int(args.candgen_M), generator=args.candgen_generator,
            )
        else:
            raise ValueError(f"unknown test_kind {cmp.test_kind!r}")

        sign_consistency[cmp.cmp_id] = _per_seed_sign(a_per_seed, b_per_seed, seeds)
        u_a, mean_a = _mean_across_seeds(a_per_seed)
        u_b, mean_b = _mean_across_seeds(b_per_seed)
        common = np.intersect1d(u_a, u_b)
        ai = np.searchsorted(u_a, common)
        bi = np.searchsorted(u_b, common)
        triples.append((cmp.cmp_id, mean_a[ai], mean_b[bi]))
        per_test_n_paired[cmp.cmp_id] = int(common.size)
        per_test_kind[cmp.cmp_id] = cmp.test_kind
        per_test_n_min[cmp.cmp_id] = cmp.n_min

    df_local = paired_family_report(
        triples,
        alpha=float(args.alpha),
        correction="holm",
        n_bootstrap=int(args.n_bootstrap),
        seed=0,
        alternative="two-sided",
    )
    df_local["correction_family"] = "sprint5_local_n6"

    raw = list(df_local["p_raw"])
    holm_n22 = holm_pvalues(
        raw + [1.0] * (PRIMARY_FAMILY_SIZE_CUMULATIVE - len(raw))
    )
    df_local["p_adj_prereg22"] = [min(1.0, holm_n22[i]) for i in range(len(raw))]
    df_local["reject_prereg22"] = df_local["p_adj_prereg22"] < float(args.alpha)

    decision_rows: list[dict[str, object]] = []
    for _, row in df_local.iterrows():
        name = str(row["name"])
        sc = sign_consistency.get(name, {})
        signs = list(sc.values())
        sign_ok = bool(signs and all(s > 0 for s in signs))
        delta_ok = bool(float(row["mean_delta"]) >= DELTA_THRESHOLD)
        n_paired = per_test_n_paired.get(name, 0)
        n_ok = bool(n_paired >= per_test_n_min.get(name, 0))
        p_ok_local = bool(row["reject"])
        p_ok_cum = bool(row["reject_prereg22"])
        if not n_ok:
            decision_local = "INCONCLUSIVE"
            decision_cum = "INCONCLUSIVE"
        else:
            decision_local = (
                "PASS" if (delta_ok and sign_ok and p_ok_local) else "NEGATIVE"
            )
            decision_cum = (
                "PASS" if (delta_ok and sign_ok and p_ok_cum) else "NEGATIVE"
            )
        decision_rows.append({
            "name": name,
            "test_kind": per_test_kind.get(name, ""),
            "n_paired": int(n_paired),
            "n_min": int(per_test_n_min.get(name, 0)),
            "delta_threshold": DELTA_THRESHOLD,
            "delta_ok": delta_ok,
            "sign_consistency_seeds": ",".join(
                f"{s}:{sc[s]:+d}" for s in sorted(sc)
            ),
            "sign_ok": sign_ok,
            "p_ok_local_n6": p_ok_local,
            "p_ok_prereg22": p_ok_cum,
            "decision_local_n6": decision_local,
            "decision_prereg22": decision_cum,
        })
    df_decisions = pd.DataFrame(decision_rows)
    df_out = df_local.merge(df_decisions, on="name", how="left")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out_csv, index=False)
    print(f"wrote {args.out_csv} ({len(df_out)} rows)")
    print()
    print(
        df_out[[
            "name", "n_paired", "mean_delta", "p_raw",
            "p_adj", "p_adj_prereg22",
            "decision_local_n6", "decision_prereg22",
        ]].to_string(index=False),
    )

    h6 = df_out[df_out["name"].str.startswith("H6")]
    if not h6.empty:
        pass_h6 = (h6["decision_local_n6"] == "PASS").any()
        h7 = df_out[df_out["name"].str.startswith("H7")]
        all_h7_pass = (h7["decision_local_n6"] == "PASS").all() if not h7.empty else False
        any_h7_fail = (h7["decision_local_n6"] != "PASS").any() if not h7.empty else False
        print()
        if pass_h6:
            print(
                "[Sprint 5 headline] PASS H6 — substrate matters claim INCLUDED. "
                "→ Trigger Sprint 5b LightGCN pre-registration."
            )
        elif any_h7_fail:
            print(
                "[Sprint 5 headline] H7 NEGATIVE — graph substrate may be "
                "broken (does not clear stats_only). Halt and diagnose."
            )
        elif all_h7_pass:
            print(
                "[Sprint 5 headline] NEGATIVE H6, PASS H7 — substrate doesn't "
                "matter beyond content-HSK. Substrate-claim CLOSED."
            )
        else:
            print("[Sprint 5 headline] Mixed result — see decision columns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
