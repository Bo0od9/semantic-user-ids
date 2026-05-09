"""Paired Wilcoxon and Holm correction for the efficiency-frontier family."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.stats.paired import paired_family_report  # noqa: E402

ROOT = SAVED_DIR / "efficiency_frontier"

DEFAULT_M_LIST = [50, 100, 200, 500, 1000, 2000, 5000, 10000]

_POLICY_INVARIANT_GENERATORS: frozenset[str] = frozenset({
    "global_pop",
    "hsk_prefix3_distinct_real",
})


@dataclass(frozen=True)
class Comparison:
    """A single paired comparison in the family."""

    name: str
    gen_a_filter: str
    gen_b_filter: str
    treatment_variant: str
    control_variant: str


def _apply_policy_suffix(generator: str, eff_policy: str) -> str:
    """Return a variant label with a policy suffix for compat generators."""
    if generator in _POLICY_INVARIANT_GENERATORS:
        return generator
    return f"{generator}_{eff_policy}"


def _build_families(eff_policy: str) -> tuple[list[Comparison], list[Comparison]]:
    """Build primary/secondary families with treatment/control labels"""

    def _mk(name: str, gen_a: str, gen_b: str) -> Comparison:
        return Comparison(
            name=name,
            gen_a_filter=gen_a,
            gen_b_filter=gen_b,
            treatment_variant=_apply_policy_suffix(gen_a, eff_policy),
            control_variant=_apply_policy_suffix(gen_b, eff_policy),
        )

    primary = [
        _mk("H2_compat_real_vs_global_pop",
            "compat_prefix_pop_real", "global_pop"),
        _mk("H2_compat_real_vs_compat_permuted_user",
            "compat_prefix_pop_real", "compat_prefix_pop_compat_permuted_user"),
        _mk("H2a_compat_vs_hsk_prefix3",
            "compat_prefix_pop_real", "hsk_prefix3_distinct_real"),
    ]
    secondary = [
        _mk("H2b_compat_real_vs_compat_permuted_item",
            "compat_prefix_pop_real", "compat_prefix_pop_compat_permuted_item"),
        _mk("H2b_compat_real_vs_compat_random_hash_item",
            "compat_prefix_pop_real", "compat_prefix_pop_compat_random_hash_item"),
        _mk("H2b_compat_real_vs_compat_random_hash_user",
            "compat_prefix_pop_real", "compat_prefix_pop_compat_random_hash_user"),
    ]
    return primary, secondary


def _load_per_user(seeds: list[int], root: Path) -> pl.DataFrame:
    """Load and concat per_user.parquet across seeds from a given saved/<subdir>."""
    frames = []
    for seed in seeds:
        path = root / f"seed{seed}" / "per_user.parquet"
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        df = pl.read_parquet(path).with_columns(pl.lit(seed).alias("seed"))
        frames.append(df)
    if not frames:
        raise RuntimeError(f"no per_user.parquet files found under {root}")
    return pl.concat(frames, how="diagonal_relaxed")


def _per_uid_mean(df: pl.DataFrame, generator: str, M: int, split: str, metric: str) -> pd.DataFrame:
    """Return DataFrame indexed by uid with single column = per-user mean across seeds."""
    sub = (
        df.filter(
            (pl.col("generator") == generator)
            & (pl.col("M") == M)
            & (pl.col("split") == split)
        )
        .select(["uid", metric])
        .group_by("uid")
        .agg(pl.col(metric).mean().alias(metric))
        .sort("uid")
    )
    pdf = sub.to_pandas().set_index("uid")
    return pdf


def _comparisons(
    df: pl.DataFrame,
    family: list[Comparison],
    M: int,
    split: str,
    metric: str,
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], dict[str, tuple[str, str]]]:
    """Build the paired_family_report input for one (M, split, metric) cell."""
    pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
    label_map: dict[str, tuple[str, str]] = {}
    for c in family:
        a = _per_uid_mean(df, c.gen_a_filter, M, split, metric)
        b = _per_uid_mean(df, c.gen_b_filter, M, split, metric)
        if a.empty or b.empty:
            print(f"[skip] {c.name} M={M} split={split}: missing data for "
                  f"{c.gen_a_filter} or {c.gen_b_filter}")
            continue
        common = a.index.intersection(b.index)
        if len(common) == 0:
            print(f"[skip] {c.name} M={M}: no common uids")
            continue
        a_arr = a.loc[common, metric].to_numpy(dtype=np.float64)
        b_arr = b.loc[common, metric].to_numpy(dtype=np.float64)
        pairs.append((c.name, a_arr, b_arr))
        label_map[c.name] = (c.treatment_variant, c.control_variant)
    return pairs, label_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--Ms", type=int, nargs="+", default=DEFAULT_M_LIST)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--metric", default="ndcg@10")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument(
        "--subdir",
        type=str,
        default="efficiency_frontier",
        help=(
            "saved/<subdir>/seed{seed}/per_user.parquet source. Default: "
            "'efficiency_frontier'. Use 'efficiency_frontier_seenfix' for the "
            "post-2026-05-09 exclude_seen-bug-fix recompute."
        ),
    )
    ap.add_argument(
        "--out-csv",
        type=str,
        default="compat_candidate_generation_stats.csv",
        help="basename inside results/ for the output stats CSV.",
    )
    ap.add_argument(
        "--effective-seen-policy",
        choices=["keep_seen", "exclude_seen", "auto"],
        default="auto",
        help=(
            "Per-row label written into the output CSV column "
            "``effective_seen_policy``. With 'auto' (default) it is read from "
            "the first available config.json under the chosen --subdir. Also "
            "used as suffix in ``treatment_variant`` / ``control_variant`` "
            "labels."
        ),
    )
    ap.add_argument(
        "--seen-policy",
        choices=["keep_seen", "exclude_seen"],
        default=None,
        help=(
            "Alias for ``--effective-seen-policy`` (форма из "
            "fix_instruction Часть 6). Если задано вместе с "
            "``--effective-seen-policy`` и значения различаются — ошибка."
        ),
    )
    args = ap.parse_args()

    if args.seen_policy is not None:
        if args.effective_seen_policy != "auto" and args.effective_seen_policy != args.seen_policy:
            raise SystemExit(
                f"--seen-policy={args.seen_policy} конфликтует с "
                f"--effective-seen-policy={args.effective_seen_policy}; "
                "укажите только один из них или согласованные значения."
            )
        args.effective_seen_policy = args.seen_policy

    root = SAVED_DIR / args.subdir
    df = _load_per_user(args.seeds, root)
    print(f"loaded {df.shape[0]} per-user rows from seeds {args.seeds} ({root})")

    available_generators = set(df["generator"].unique().to_list())
    required_generators = {"compat_prefix_pop_real", "global_pop"}
    missing = required_generators - available_generators
    if missing:
        raise RuntimeError(
            f"Required generators missing from per_user.parquet under {root}: "
            f"{sorted(missing)}. Available: {sorted(available_generators)}."
        )

    eff_policy = args.effective_seen_policy
    if eff_policy == "auto":
        eff_policy_resolved: str | None = None
        for seed in args.seeds:
            cfg_path = root / f"seed{seed}" / "config.json"
            if cfg_path.exists():
                with open(cfg_path) as f:
                    cfg = json.load(f)
                eff_policy_resolved = cfg.get("seen_policy")
                if eff_policy_resolved:
                    break
        eff_policy = eff_policy_resolved or "unknown"
    if eff_policy not in {"keep_seen", "exclude_seen"}:
        raise RuntimeError(
            f"Cannot determine effective seen-policy for subdir {root} "
            f"(resolved: {eff_policy!r}). Pass --seen-policy or "
            "--effective-seen-policy explicitly to avoid silent mislabeling "
            "of ``treatment_variant`` / ``control_variant`` columns."
        )
    print(f"effective_seen_policy for this run: {eff_policy}")

    primary_family, secondary_family = _build_families(eff_policy)

    rows: list[dict[str, object]] = []
    for M in args.Ms:
        primary, primary_labels = _comparisons(df, primary_family, M, args.split, args.metric)
        if primary:
            primary_df = paired_family_report(
                primary,
                alpha=args.alpha,
                correction="holm",
                n_bootstrap=args.n_bootstrap,
                seed=0,
                alternative="two-sided",
            )
            for _, r in primary_df.iterrows():
                tv, cv = primary_labels[r["name"]]
                rows.append({
                    "family": "H2_primary_size3",
                    "comparison_id": r["name"],
                    "treatment_variant": tv,
                    "control_variant": cv,
                    "M": int(M),
                    "split": args.split,
                    "metric": args.metric,
                    "effective_seen_policy": eff_policy,
                    "n_paired": int(r["n"]),
                    "mean_delta": float(r["mean_delta"]),
                    "median_delta": float(r["median_delta"]),
                    "frac_improved": float(r["frac_improved"]),
                    "ci_lo": float(r["ci_lo"]),
                    "ci_hi": float(r["ci_hi"]),
                    "cohens_dz": float(r["cohens_dz"]),
                    "p_raw": float(r["p_raw"]),
                    "p_adj_holm_localfamily": float(r["p_adj"]),
                    "reject_localfamily": bool(r["reject"]),
                })

        secondary, secondary_labels = _comparisons(df, secondary_family, M, args.split, args.metric)
        if secondary:
            sec_df = paired_family_report(
                secondary,
                alpha=args.alpha,
                correction="holm",
                n_bootstrap=args.n_bootstrap,
                seed=0,
                alternative="two-sided",
            )
            for _, r in sec_df.iterrows():
                tv, cv = secondary_labels[r["name"]]
                rows.append({
                    "family": "H2b_secondary_exploratory_size3",
                    "comparison_id": r["name"],
                    "treatment_variant": tv,
                    "control_variant": cv,
                    "M": int(M),
                    "split": args.split,
                    "metric": args.metric,
                    "effective_seen_policy": eff_policy,
                    "n_paired": int(r["n"]),
                    "mean_delta": float(r["mean_delta"]),
                    "median_delta": float(r["median_delta"]),
                    "frac_improved": float(r["frac_improved"]),
                    "ci_lo": float(r["ci_lo"]),
                    "ci_hi": float(r["ci_hi"]),
                    "cohens_dz": float(r["cohens_dz"]),
                    "p_raw": float(r["p_raw"]),
                    "p_adj_holm_localfamily": float(r["p_adj"]),
                    "reject_localfamily": bool(r["reject"]),
                })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        sprint2_csv = RESULTS_DIR / "stats_semantic_compat_reranker.csv"
        carryover_p_raws: list[float] = []
        if sprint2_csv.exists():
            s2 = pd.read_csv(sprint2_csv)
            primary_mask = s2.get("family", pd.Series(["primary"] * len(s2))) == "primary"
            primary_p = s2.loc[primary_mask, "p_raw"].dropna().tolist() if "p_raw" in s2.columns else []
            carryover_p_raws.extend([float(p) for p in primary_p[:4]])
        m1000_mask = (out_df["family"] == "H2_primary_size3") & (out_df["M"] == 1000)
        m1000_p = out_df.loc[m1000_mask, "p_raw"].tolist()
        prereg_p_raws = list(carryover_p_raws) + list(m1000_p)
        if prereg_p_raws:
            from src.stats.paired import holm_pvalues
            adj = holm_pvalues(prereg_p_raws)
            n_carry = len(carryover_p_raws)
            adj_for_h2 = adj[n_carry:]
            indices = out_df[m1000_mask].index.tolist()
            out_df["p_adj_holm_prereg9"] = float("nan")
            for idx, p_adj_val in zip(indices, adj_for_h2, strict=False):
                out_df.at[idx, "p_adj_holm_prereg9"] = float(p_adj_val)
            out_df["reject_prereg9"] = (out_df["p_adj_holm_prereg9"] < args.alpha)
        else:
            out_df["p_adj_holm_prereg9"] = float("nan")
            out_df["reject_prereg9"] = False

    out = RESULTS_DIR / args.out_csv
    out_df.to_csv(out, index=False)
    print(f"\nwrote {out}: {out_df.shape}")
    if not out_df.empty:
        print("\n=== M=1000 primary H2 family ===")
        print(out_df[(out_df["family"] == "H2_primary_size3") & (out_df["M"] == 1000)][[
            "comparison_id", "n_paired", "mean_delta", "ci_lo", "ci_hi",
            "p_raw", "p_adj_holm_localfamily", "reject_localfamily",
            "p_adj_holm_prereg9", "reject_prereg9",
        ]].to_string(index=False))


if __name__ == "__main__":
    main()
