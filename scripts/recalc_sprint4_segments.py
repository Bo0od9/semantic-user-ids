"""Final segment revalidation with the full controls matrix."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.stats.paired import paired_family_report  # noqa: E402

from run_segment_analysis import (  # noqa: E402
    PREREG_YAML,
    _build_segments,
    _load_npz_per_user,
    _per_uid_mean_npz,
    _per_uid_mean_pl,
    _segment_mask,
)


def _load_parquet_full_root(root: Path, seeds: Sequence[int]) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for s in seeds:
        path = root / f"seed{s}" / "per_user.parquet"
        frames.append(pl.read_parquet(path).with_columns(pl.lit(s).alias("seed")))
    return pl.concat(frames, how="diagonal_relaxed")


POLICY_ROOTS: dict[str, Path] = {
    "keep_seen": SAVED_DIR / "efficiency_frontier_keep_seen",
    "exclude_seen": SAVED_DIR / "efficiency_frontier_exclude_seen",
    "mixed_legacy": SAVED_DIR / "efficiency_frontier",
}




@dataclass(frozen=True)
class CompatPair:
    """R1-style: paired NPZ per_user_at10.npz."""

    name: str
    treatment_slug: str
    baseline_slug: str


@dataclass(frozen=True)
class CandgenPair:
    """R-style: paired parquet generator filter."""

    name: str
    treatment_gen: str
    baseline_gen: str


COMPAT_PAIRS: list[CompatPair] = [
    CompatPair(
        "R1a_compat_real_vs_stats_only",
        "catboost_compat_compat_strong_compat_real_seed{seed}",
        "catboost_compat_stats_only_seed{seed}",
    ),
    CompatPair(
        "R1b_compat_permuted_user_vs_stats_only",
        "catboost_compat_compat_strong_compat_permuted_user_seed{seed}",
        "catboost_compat_stats_only_seed{seed}",
    ),
    CompatPair(
        "R1c_compat_permuted_item_vs_stats_only",
        "catboost_compat_compat_strong_compat_permuted_item_seed{seed}",
        "catboost_compat_stats_only_seed{seed}",
    ),
    CompatPair(
        "R1d_compat_random_hash_user_vs_stats_only",
        "catboost_compat_compat_strong_compat_random_hash_user_seed{seed}",
        "catboost_compat_stats_only_seed{seed}",
    ),
    CompatPair(
        "R1e_compat_random_hash_item_vs_stats_only",
        "catboost_compat_compat_strong_compat_random_hash_item_seed{seed}",
        "catboost_compat_stats_only_seed{seed}",
    ),
    CompatPair(
        "R1f_compat_real_vs_permuted_user",
        "catboost_compat_compat_strong_compat_real_seed{seed}",
        "catboost_compat_compat_strong_compat_permuted_user_seed{seed}",
    ),
    CompatPair(
        "R1g_compat_real_vs_random_hash_item",
        "catboost_compat_compat_strong_compat_real_seed{seed}",
        "catboost_compat_compat_strong_compat_random_hash_item_seed{seed}",
    ),
]

CANDGEN_PAIRS: list[CandgenPair] = [
    CandgenPair(
        "R2_compat_real_vs_global_pop",
        "compat_prefix_pop_real",
        "global_pop",
    ),
    CandgenPair(
        "R3_compat_real_vs_hsk_prefix3",
        "compat_prefix_pop_real",
        "hsk_prefix3_distinct_real",
    ),
    CandgenPair(
        "R4_compat_real_vs_continuous_knn",
        "compat_prefix_pop_real",
        "continuous_knn",
    ),
    CandgenPair(
        "R5_compat_real_vs_compat_permuted_user_candgen",
        "compat_prefix_pop_real",
        "compat_prefix_pop_compat_permuted_user",
    ),
]

SEGMENT_DIMS: list[tuple[str, list[str]]] = [
    (
        "history_length_segment",
        ["low_history", "mid_history", "high_history"],
    ),
    (
        "mainstreamness_segment",
        ["mainstreamness_low", "mainstreamness_mid", "mainstreamness_high"],
    ),
    (
        "semantic_stability_segment",
        ["semantic_stability_stable", "semantic_stability_unstable"],
    ),
    (
        "tailness_segment",
        ["tailness_low", "tailness_mid", "tailness_high"],
    ),
    (
        "taste_entropy_segment",
        ["taste_entropy_low", "taste_entropy_mid", "taste_entropy_high"],
    ),
    (
        "repeatness_segment",
        ["repeatness_low", "repeatness_mid", "repeatness_high"],
    ),
]




def _load_compat_per_user(slug: str, seeds: Sequence[int]) -> pd.DataFrame:
    """Load per_user_at10.npz across seeds; columns: uid, ndcg, recall, seed."""
    return _load_npz_per_user(slug, seeds)


def _build_compat_arrays(
    pair: CompatPair, seeds: Sequence[int]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[pd.Series, pd.Series]]]:
    """Return (npz_treat, npz_base, mean-per-uid arrays {metric → (a, b)})."""
    treat = _load_compat_per_user(pair.treatment_slug, seeds)
    base = _load_compat_per_user(pair.baseline_slug, seeds)
    arrays: dict[str, tuple[pd.Series, pd.Series]] = {}
    for metric in ("ndcg", "recall"):
        a = _per_uid_mean_npz(treat, metric)
        b = _per_uid_mean_npz(base, metric)
        common = a.index.intersection(b.index)
        arrays[metric] = (a.loc[common], b.loc[common])
    return treat, base, arrays


def _build_candgen_arrays(
    pair: CandgenPair, parquet_full: pl.DataFrame, M: int, split: str
) -> dict[str, tuple[pd.Series, pd.Series]]:
    arrays: dict[str, tuple[pd.Series, pd.Series]] = {}
    for metric_pq, metric_short in (("ndcg@10", "ndcg"), ("recall@10", "recall")):
        a = _per_uid_mean_pl(parquet_full, pair.treatment_gen, M, split, metric_pq)
        b = _per_uid_mean_pl(parquet_full, pair.baseline_gen, M, split, metric_pq)
        common = a.index.intersection(b.index)
        arrays[metric_short] = (a.loc[common], b.loc[common])
    return arrays




def _per_seed_compat_signs(
    pair: CompatPair,
    seeds: Sequence[int],
    seg_dim: str,
    seg_label: str,
    metric: str,
    segments: pd.DataFrame,
    npz_treat: pd.DataFrame,
    npz_base: pd.DataFrame,
) -> tuple[int, list[float]]:
    deltas: list[float] = []
    for s in seeds:
        a_seed = npz_treat[npz_treat["seed"] == s].set_index("uid")[metric]
        b_seed = npz_base[npz_base["seed"] == s].set_index("uid")[metric]
        common = a_seed.index.intersection(b_seed.index)
        a_seed = a_seed.loc[common]
        b_seed = b_seed.loc[common]
        mask = _segment_mask(segments, seg_dim, seg_label, a_seed.index)
        if mask.sum() == 0:
            deltas.append(0.0)
            continue
        delta = float((a_seed.to_numpy()[mask] - b_seed.to_numpy()[mask]).mean())
        deltas.append(delta)
    n_pos = sum(1 for d in deltas if d > 0)
    return n_pos, deltas


def _per_seed_candgen_signs(
    pair: CandgenPair,
    seeds: Sequence[int],
    seg_dim: str,
    seg_label: str,
    metric: str,
    segments: pd.DataFrame,
    parquet_full: pl.DataFrame,
    M: int,
    split: str,
) -> tuple[int, list[float]]:
    metric_pq = "ndcg@10" if metric == "ndcg" else "recall@10"
    deltas: list[float] = []
    for s in seeds:
        sub = parquet_full.filter(
            (pl.col("seed") == s)
            & (pl.col("M") == M)
            & (pl.col("split") == split)
        )
        a_pl = sub.filter(pl.col("generator") == pair.treatment_gen).sort("uid")
        b_pl = sub.filter(pl.col("generator") == pair.baseline_gen).sort("uid")
        a_seed = pd.Series(a_pl[metric_pq].to_numpy(), index=a_pl["uid"].to_numpy())
        b_seed = pd.Series(b_pl[metric_pq].to_numpy(), index=b_pl["uid"].to_numpy())
        common = a_seed.index.intersection(b_seed.index)
        a_seed = a_seed.loc[common]
        b_seed = b_seed.loc[common]
        mask = _segment_mask(segments, seg_dim, seg_label, a_seed.index)
        if mask.sum() == 0:
            deltas.append(0.0)
            continue
        delta = float((a_seed.to_numpy()[mask] - b_seed.to_numpy()[mask]).mean())
        deltas.append(delta)
    n_pos = sum(1 for d in deltas if d > 0)
    return n_pos, deltas


def _descriptive_grid_compat(
    pair: CompatPair,
    seeds: Sequence[int],
    segments: pd.DataFrame,
    npz_treat: pd.DataFrame,
    npz_base: pd.DataFrame,
) -> list[dict]:
    rows: list[dict] = []
    for metric in ("ndcg", "recall"):
        for seg_dim, labels in SEGMENT_DIMS:
            for label in labels:
                for s in seeds:
                    a_seed = npz_treat[npz_treat["seed"] == s].set_index("uid")[metric]
                    b_seed = npz_base[npz_base["seed"] == s].set_index("uid")[metric]
                    common = a_seed.index.intersection(b_seed.index)
                    if len(common) == 0:
                        continue
                    a_seed = a_seed.loc[common]
                    b_seed = b_seed.loc[common]
                    mask = _segment_mask(segments, seg_dim, label, a_seed.index)
                    n = int(mask.sum())
                    if n == 0:
                        continue
                    a_vals = a_seed.to_numpy()[mask]
                    b_vals = b_seed.to_numpy()[mask]
                    rows.append(
                        {
                            "method_pair": pair.name,
                            "metric": metric,
                            "segment_dimension": seg_dim,
                            "segment_label": label,
                            "seed": s,
                            "n_users": n,
                            "mean_treatment": float(a_vals.mean()),
                            "mean_baseline": float(b_vals.mean()),
                            "mean_delta": float((a_vals - b_vals).mean()),
                            "seen_policy": "policy_invariant",
                        }
                    )
    return rows


def _descriptive_grid_candgen(
    pair: CandgenPair,
    seeds: Sequence[int],
    segments: pd.DataFrame,
    parquet_full: pl.DataFrame,
    M: int,
    split: str,
    seen_policy: str,
) -> list[dict]:
    rows: list[dict] = []
    for metric_pq, metric_short in (("ndcg@10", "ndcg"), ("recall@10", "recall")):
        for seg_dim, labels in SEGMENT_DIMS:
            for label in labels:
                for s in seeds:
                    sub = parquet_full.filter(
                        (pl.col("seed") == s)
                        & (pl.col("M") == M)
                        & (pl.col("split") == split)
                    )
                    a_pl = sub.filter(pl.col("generator") == pair.treatment_gen).sort("uid")
                    b_pl = sub.filter(pl.col("generator") == pair.baseline_gen).sort("uid")
                    if len(a_pl) == 0 or len(b_pl) == 0:
                        continue
                    a_seed = pd.Series(
                        a_pl[metric_pq].to_numpy(), index=a_pl["uid"].to_numpy()
                    )
                    b_seed = pd.Series(
                        b_pl[metric_pq].to_numpy(), index=b_pl["uid"].to_numpy()
                    )
                    common = a_seed.index.intersection(b_seed.index)
                    if len(common) == 0:
                        continue
                    a_seed = a_seed.loc[common]
                    b_seed = b_seed.loc[common]
                    mask = _segment_mask(segments, seg_dim, label, a_seed.index)
                    n = int(mask.sum())
                    if n == 0:
                        continue
                    a_vals = a_seed.to_numpy()[mask]
                    b_vals = b_seed.to_numpy()[mask]
                    rows.append(
                        {
                            "method_pair": pair.name,
                            "metric": metric_short,
                            "segment_dimension": seg_dim,
                            "segment_label": label,
                            "seed": s,
                            "n_users": n,
                            "mean_treatment": float(a_vals.mean()),
                            "mean_baseline": float(b_vals.mean()),
                            "mean_delta": float((a_vals - b_vals).mean()),
                            "seen_policy": seen_policy,
                        }
                    )
    return rows




def _stats_compat(
    pair: CompatPair,
    seeds: Sequence[int],
    segments: pd.DataFrame,
    arrays: dict[str, tuple[pd.Series, pd.Series]],
    npz_treat: pd.DataFrame,
    npz_base: pd.DataFrame,
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """Per (segment_dim × label × metric) paired Wilcoxon for one CompatPair."""
    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    diag: list[dict] = []
    for metric in ("ndcg",):
        a_full, b_full = arrays[metric]
        for seg_dim, labels in SEGMENT_DIMS:
            for label in labels:
                mask = _segment_mask(segments, seg_dim, label, a_full.index)
                n = int(mask.sum())
                if n < 30:
                    continue
                a = a_full.to_numpy()[mask]
                b = b_full.to_numpy()[mask]
                cell_name = f"{pair.name}__{seg_dim}__{label}"
                triples.append((cell_name, a, b))
                n_pos, deltas = _per_seed_compat_signs(
                    pair, seeds, seg_dim, label, metric, segments, npz_treat, npz_base
                )
                diag.append(
                    {
                        "name": cell_name,
                        "method_pair": pair.name,
                        "segment_dimension": seg_dim,
                        "segment_label": label,
                        "metric": metric,
                        "sign_n_positive_seeds": n_pos,
                        "delta_seed42": deltas[0],
                        "delta_seed43": deltas[1],
                        "delta_seed44": deltas[2],
                        "seen_policy": "policy_invariant",
                    }
                )
    if not triples:
        return pd.DataFrame()
    rep = paired_family_report(triples, correction="holm", n_bootstrap=n_bootstrap)
    rep = rep.merge(pd.DataFrame(diag), on="name", how="left")
    rep["family"] = pair.name
    return rep


def _stats_candgen(
    pair: CandgenPair,
    seeds: Sequence[int],
    segments: pd.DataFrame,
    arrays: dict[str, tuple[pd.Series, pd.Series]],
    parquet_full: pl.DataFrame,
    M: int,
    split: str,
    seen_policy: str,
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    diag: list[dict] = []
    for metric in ("ndcg",):
        a_full, b_full = arrays[metric]
        for seg_dim, labels in SEGMENT_DIMS:
            for label in labels:
                mask = _segment_mask(segments, seg_dim, label, a_full.index)
                n = int(mask.sum())
                if n < 30:
                    continue
                a = a_full.to_numpy()[mask]
                b = b_full.to_numpy()[mask]
                cell_name = f"{pair.name}__{seg_dim}__{label}"
                triples.append((cell_name, a, b))
                n_pos, deltas = _per_seed_candgen_signs(
                    pair, seeds, seg_dim, label, metric, segments,
                    parquet_full, M, split,
                )
                diag.append(
                    {
                        "name": cell_name,
                        "method_pair": pair.name,
                        "segment_dimension": seg_dim,
                        "segment_label": label,
                        "metric": metric,
                        "sign_n_positive_seeds": n_pos,
                        "delta_seed42": deltas[0],
                        "delta_seed43": deltas[1],
                        "delta_seed44": deltas[2],
                        "seen_policy": seen_policy,
                    }
                )
    if not triples:
        return pd.DataFrame()
    rep = paired_family_report(triples, correction="holm", n_bootstrap=n_bootstrap)
    rep = rep.merge(pd.DataFrame(diag), on="name", how="left")
    rep["family"] = pair.name
    return rep


def _global_holm(stats: pd.DataFrame) -> pd.DataFrame:
    """Add `p_adj_holm_global` over all stats rows."""
    if stats.empty:
        stats["p_adj_holm_global"] = np.nan
        return stats
    p = stats["p_raw"].to_numpy()
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = p[idx] * (n - rank)
        running_max = max(running_max, min(1.0, cand))
        adj[idx] = running_max
    stats = stats.copy()
    stats["p_adj_holm_global"] = adj
    return stats




def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=("test", "val"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--M", type=int, default=1000)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Print weighted-mean sanity check vs aggregate metrics.",
    )
    parser.add_argument(
        "--seg-codes-seed", type=int, default=42,
        help="Seed used for HSK codes when assigning semantic_stability segment.",
    )
    parser.add_argument(
        "--seen-policy",
        choices=("keep_seen", "exclude_seen", "both", "mixed_legacy"),
        default="both",
        help="Candgen seen-policy. 'both' writes two output pairs "
             "(keep_seen and exclude_seen). 'mixed_legacy' points at "
             "saved/efficiency_frontier (pre Block C+, deprecated).",
    )
    parser.add_argument(
        "--frontier-root",
        type=Path,
        default=None,
        help="Override efficiency_frontier root directory (escape hatch). "
             "If provided, --seen-policy is ignored and a single output is "
             "written under suffix 'custom'.",
    )
    args = parser.parse_args(argv)

    if args.frontier_root is not None:
        POLICY_ROOTS["custom"] = args.frontier_root
        policies = ["custom"]
    elif args.seen_policy == "both":
        policies = ["keep_seen", "exclude_seen"]
    else:
        policies = [args.seen_policy]

    import yaml
    prereg = yaml.safe_load(PREREG_YAML.read_text())

    print("[E1] Building segments (uses HSK codes seed=42)...")
    seg = _build_segments(prereg, seed_for_codes=args.seg_codes_seed)
    print(f"  {len(seg.by_uid)} users assigned.")

    print(f"[E1] Loading {len(COMPAT_PAIRS)} compat pairs (NPZ × {len(args.seeds)} seeds)...")
    compat_grid_rows: list[dict] = []
    compat_stats_frames: list[pd.DataFrame] = []
    for pair in COMPAT_PAIRS:
        npz_treat, npz_base, arrays = _build_compat_arrays(pair, args.seeds)
        print(f"  ✓ {pair.name}: {len(arrays['ndcg'][0])} users")
        compat_grid_rows.extend(
            _descriptive_grid_compat(pair, args.seeds, seg.by_uid, npz_treat, npz_base)
        )
        rep = _stats_compat(
            pair, args.seeds, seg.by_uid, arrays, npz_treat, npz_base,
            n_bootstrap=args.n_bootstrap,
        )
        if not rep.empty:
            compat_stats_frames.append(rep)

    for policy in policies:
        root = POLICY_ROOTS[policy]
        print(f"\n[E1] === seen-policy={policy} (root={root}) ===")
        print(f"[E1] Loading {len(CANDGEN_PAIRS)} candgen pairs (parquet × {len(args.seeds)} seeds)...")
        parquet_full = _load_parquet_full_root(root, args.seeds)
        candgen_grid_rows: list[dict] = []
        candgen_stats_frames: list[pd.DataFrame] = []
        for pair in CANDGEN_PAIRS:
            try:
                arrays = _build_candgen_arrays(pair, parquet_full, args.M, args.split)
            except Exception as e:
                print(f"  ⚠ {pair.name}: SKIP — {e}")
                continue
            if len(arrays["ndcg"][0]) == 0:
                print(f"  ⚠ {pair.name}: empty intersection — SKIP")
                continue
            print(f"  ✓ {pair.name}: {len(arrays['ndcg'][0])} users")
            candgen_grid_rows.extend(
                _descriptive_grid_candgen(
                    pair, args.seeds, seg.by_uid, parquet_full, args.M, args.split,
                    seen_policy=policy,
                )
            )
            rep = _stats_candgen(
                pair, args.seeds, seg.by_uid, arrays, parquet_full,
                args.M, args.split, seen_policy=policy, n_bootstrap=args.n_bootstrap,
            )
            if not rep.empty:
                candgen_stats_frames.append(rep)

        desc_df = pd.DataFrame(compat_grid_rows + candgen_grid_rows)
        out_desc = RESULTS_DIR / f"segment_semantic_methods_{policy}.csv"
        desc_df.to_csv(out_desc, index=False)
        print(f"[E1] Wrote {out_desc.name}: {len(desc_df)} rows.")

        stats_df = pd.concat(compat_stats_frames + candgen_stats_frames, ignore_index=True)
        stats_df = _global_holm(stats_df)
        stats_df = stats_df.rename(columns={"p_adj": "p_adj_holm_local"})
        out_stats = RESULTS_DIR / f"stats_segment_semantic_methods_{policy}.csv"
        stats_df.to_csv(out_stats, index=False)
        print(f"[E1] Wrote {out_stats.name}: {len(stats_df)} rows.")

        if args.verify:
            print(f"\n=== VERIFICATION (seen-policy={policy}; weighted-mean per pair) ===")
            for pair_name, sub in desc_df.groupby("method_pair"):
                ndcg = sub.query("metric=='ndcg' and segment_dimension=='history_length_segment'")
                if ndcg.empty:
                    continue
                seed42 = ndcg.query("seed==42")
                wmean = (seed42["mean_treatment"] * seed42["n_users"]).sum() / seed42["n_users"].sum()
                wmean_b = (seed42["mean_baseline"] * seed42["n_users"]).sum() / seed42["n_users"].sum()
                print(f"  {pair_name}: weighted_NDCG@10 (seed=42, history_length) — "
                      f"treat={wmean:.4f}, base={wmean_b:.4f}, Δ={wmean-wmean_b:+.4f}")

        print(f"\n=== DECISIONS (seen-policy={policy}; Holm-local within method_pair) ===")
        for fam, sub in stats_df.groupby("family"):
            passes = sub[
                (sub["mean_delta"] > 0)
                & (sub["p_adj_holm_local"] < 0.05)
                & (sub["sign_n_positive_seeds"] == 3)
            ]
            print(f"  {fam}: {len(passes)}/{len(sub)} PASS")

    print("\n[E1] Done.")


if __name__ == "__main__":
    main()
