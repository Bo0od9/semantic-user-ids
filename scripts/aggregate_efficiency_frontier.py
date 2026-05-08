"""Aggregate efficiency-frontier runs across seeds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402

ROOT = SAVED_DIR / "efficiency_frontier"

NUM_COLS = [
    "candidate_recall@M",
    "candidate_hitrate@M",
    "candidate_coverage",
    "rerank_recall@10",
    "rerank_ndcg@10",
    "rerank_hitrate@10",
    "rerank_coverage@10",
    "ratio_ndcg10_to_full",
    "long_tail_recall@10",
    "novelty@10",
    "intra_list_diversity@10",
    "gini@10",
]

THRESHOLDS = (0.90, 0.95, 0.97)


def _full_catalog_ndcg10(seeds: list[int]) -> dict[str, float]:
    """Read SASRec-ID full-catalog NDCG@10 mean across seeds, per split."""
    by_split: dict[str, list[float]] = {"val": [], "test": []}
    for seed in seeds:
        path = REPO_ROOT / "saved" / f"sasrec_id_seed{seed}" / "metrics.json"
        if not path.exists():
            print(f"[warn] missing {path}; skipping seed {seed}")
            continue
        with open(path) as f:
            d = json.load(f)
        for sp in by_split:
            if sp in d:
                by_split[sp].append(float(d[sp]["ndcg"]["10"]))
    return {sp: float(sum(vs) / len(vs)) for sp, vs in by_split.items() if vs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out-tag", type=str, default=None)
    ap.add_argument(
        "--substrate", type=str, default="content",
        choices=["content", "n2v", "louvain"],
        help=("Substrate label written into the substrate column and used to "
              "select per-substrate efficiency_frontier subdir. "
              "default = content (Sprint 3 baseline)."),
    )
    ap.add_argument(
        "--out-subdir", type=str, default=None,
        help=("Override saved/<subdir>/seed{seed}/summary.csv source. "
              "Defaults: 'efficiency_frontier' (content), "
              "'efficiency_frontier_n2v', 'efficiency_frontier_louvain'."),
    )
    ap.add_argument(
        "--out-csv", type=str, default=None,
        help="Override results/<file>.csv name. Defaults preserve Sprint 3.",
    )
    ap.add_argument(
        "--allow-legacy-default-filename",
        action="store_true",
        help=(
            "Allow writing to the legacy default filename "
            "(compat_candidate_generation.csv / _full.csv). Without this "
            "flag the script refuses to use the default and requires "
            "--out-csv to be passed explicitly, preventing accidental "
            "regeneration of legacy mixed-policy artefacts."
        ),
    )
    args = ap.parse_args()

    if (
        args.out_csv is None
        and args.substrate == "content"
        and not args.allow_legacy_default_filename
    ):
        print(
            "ERROR: default --out-csv targets legacy filename "
            "'compat_candidate_generation.csv' (pre Block C+ mixed-policy). "
            "Pass --out-csv compat_candidate_generation_keep_seen.csv "
            "(or _exclude_seen.csv) for unified seen-policy aggregation, "
            "or pass --allow-legacy-default-filename if you understand the "
            "risk.",
            file=sys.stderr,
        )
        sys.exit(2)

    suffix = f"_{args.out_tag}" if args.out_tag else ""
    subdir = args.out_subdir or {
        "content": "efficiency_frontier",
        "n2v": "efficiency_frontier_n2v",
        "louvain": "efficiency_frontier_louvain",
    }[args.substrate]
    out_root = SAVED_DIR / subdir

    rows: list[pl.DataFrame] = []
    for seed in args.seeds:
        path = out_root / f"seed{seed}{suffix}" / "summary.csv"
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        df = pl.read_csv(path)
        df = df.with_columns(pl.lit(args.substrate).alias("substrate"))
        if "effective_seen_policy" not in df.columns and "seen_policy" in df.columns:
            df = df.rename({"seen_policy": "effective_seen_policy"})
        rows.append(df)

    if not rows:
        print("no data found")
        return

    full = pl.concat(rows, how="diagonal_relaxed")
    full_csv_default = "compat_candidate_generation_full.csv"
    if args.out_csv:
        full_csv = f"{Path(args.out_csv).stem}_full.csv"
    elif args.substrate != "content":
        full_csv = f"compat_candidate_generation_full_{args.substrate}.csv"
    else:
        full_csv = full_csv_default
    full_path = RESULTS_DIR / full_csv
    full.write_csv(full_path)
    print(f"wrote {full_path}: {full.shape}")

    group_cols = ["split", "generator", "M"]
    if "effective_seen_policy" in full.columns:
        group_cols.append("effective_seen_policy")
    agg_exprs = []
    for c in NUM_COLS:
        if c in full.columns:
            agg_exprs.append(pl.col(c).mean().alias(f"{c}_mean"))
            agg_exprs.append(pl.col(c).std().alias(f"{c}_std"))
    agg_exprs.append(pl.len().alias("n_seeds"))

    agg = full.group_by(group_cols).agg(agg_exprs).sort(group_cols)
    if args.out_csv:
        out_csv = args.out_csv
    elif args.substrate != "content":
        out_csv = f"compat_candidate_generation_{args.substrate}.csv"
    else:
        out_csv = "compat_candidate_generation.csv"
    out_path = RESULTS_DIR / out_csv
    agg.write_csv(out_path)
    print(f"wrote {out_path}: {agg.shape}")

    full_ref = _full_catalog_ndcg10(args.seeds)
    print(f"reference full-catalog NDCG@10 (mean across seeds): {full_ref}")
    threshold_rows: list[dict[str, object]] = []
    for split, ref_ndcg in full_ref.items():
        for thr in THRESHOLDS:
            target_ndcg = ref_ndcg * thr
            sub = agg.filter(pl.col("split") == split)
            for gen in sub.select("generator").unique().to_series().to_list():
                gen_df = sub.filter(pl.col("generator") == gen).sort("M")
                m_at_thr = None
                ndcg_at_m = None
                for row in gen_df.iter_rows(named=True):
                    if row.get("rerank_ndcg@10_mean") is None:
                        continue
                    if float(row["rerank_ndcg@10_mean"]) >= target_ndcg:
                        m_at_thr = int(row["M"])
                        ndcg_at_m = float(row["rerank_ndcg@10_mean"])
                        break
                threshold_rows.append({
                    "split": split,
                    "generator": gen,
                    "threshold_fraction": thr,
                    "target_ndcg": float(target_ndcg),
                    "M_at_threshold": m_at_thr if m_at_thr is not None else -1,
                    "ndcg_at_M": ndcg_at_m,
                    "reference_full_catalog_ndcg10": float(ref_ndcg),
                })
    thr_df = pl.DataFrame(threshold_rows).sort(["split", "threshold_fraction", "generator"])
    thr_path = RESULTS_DIR / "compat_candidate_generation_M_at_threshold.csv"
    thr_df.write_csv(thr_path)
    print(f"wrote {thr_path}: {thr_df.shape}")
    print("\n=== test split, threshold = 0.95 ===")
    print(thr_df.filter((pl.col("split") == "test") & (pl.col("threshold_fraction") == 0.95)))


if __name__ == "__main__":
    main()
