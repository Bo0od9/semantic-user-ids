"""Segment analysis of fusion variants by user history length (Path 2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from src.data.paths import (  # noqa: E402
    RESULTS_DIR,
    SAVED_DIR,
    SPLITS_METADATA_PATH,
    TRAIN_PARQUET,
)



MODELS = [
    ("sasrec_id_seed{seed}", "SASRec-ID"),
    ("fusion_3_1_real_seed{seed}", "Fusion-3.1 real (base init=0.02)"),
    ("fusion_3_1_permuted_seed{seed}", "Fusion-3.1 permuted (base init=0.02)"),
    ("fusion_3_1_init05_real_seed{seed}", "Fusion-3.1 real (init=0.5)"),
    ("fusion_3_1_init05_permuted_seed{seed}", "Fusion-3.1 permuted (init=0.5)"),
    ("fusion_3_1_pca_k12_seed{seed}", "Fusion-3.1 PCA k=12"),
    ("fusion_3_2_seed{seed}", "Fusion-3.2 frozen z_q"),
]



PAIRS = [
    (
        "S1",
        "Fusion-3.1 init05 real > SASRec-ID",
        "fusion_3_1_init05_real_seed{seed}",
        "sasrec_id_seed{seed}",
        "greater",
    ),
    (
        "S2",
        "Fusion-3.2 z_q > SASRec-ID",
        "fusion_3_2_seed{seed}",
        "sasrec_id_seed{seed}",
        "greater",
    ),
    (
        "S3",
        "Fusion-3.1 PCA k=12 > SASRec-ID",
        "fusion_3_1_pca_k12_seed{seed}",
        "sasrec_id_seed{seed}",
        "greater",
    ),
    (
        "S4",
        "Fusion-3.1 init05 real > permuted",
        "fusion_3_1_init05_real_seed{seed}",
        "fusion_3_1_init05_permuted_seed{seed}",
        "greater",
    ),
]


def _load_boundaries() -> dict:
    with SPLITS_METADATA_PATH.open() as f:
        meta = json.load(f)
    spec = meta["subgroup_boundaries"]["by_history_length"]
    return {
        "percentiles": spec["percentiles"],
        "boundaries": spec["boundaries"],
        "labels": spec["group_labels"],
        "sizes": spec["group_sizes"],
    }


def _compute_hist_len() -> pd.DataFrame:
    """Per-user history length from the train split."""
    df = pl.read_parquet(TRAIN_PARQUET).group_by("uid").len().rename({"len": "hist_len"})
    pdf = df.to_pandas()
    pdf["uid"] = pdf["uid"].astype(np.int64)
    return pdf


def _assign_segment(hist_len: pd.DataFrame, boundaries: list[int], labels: list[str]) -> pd.DataFrame:
    """Attach a ``segment`` column by bucketing ``hist_len`` with the pre-registered edges."""
    edges = [-np.inf, *boundaries, np.inf]
    out = hist_len.copy()
    out["segment"] = pd.cut(
        out["hist_len"],
        bins=edges,
        labels=labels,
        right=True,
        include_lowest=True,
    )
    return out


def _load_per_user(run_name: str) -> pd.DataFrame | None:
    path = SAVED_DIR / run_name / "per_user.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path).to_pandas()
    df["uid"] = df["uid"].astype(np.int64)
    return df[["split", "uid", "recall", "ndcg"]]


def _collect_model(slug: str, seeds: list[int]) -> pd.DataFrame:
    """Pool per-user metrics across seeds, tagged with seed."""
    frames = []
    for s in seeds:
        part = _load_per_user(slug.format(seed=s))
        if part is None:
            print(f"[warn] missing per_user.parquet for seed={s} ({slug})")
            continue
        part = part.assign(seed=s)
        frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _descriptive_table(
    seg: pd.DataFrame,
    seeds: list[int],
    splits: tuple[str, ...] = ("val", "test"),
) -> pd.DataFrame:
    """Per (model, split, segment) mean ± std pooled across (seed, uid) and per-seed means."""
    rows = []
    baseline_slug = "sasrec_id_seed{seed}"
    baseline_df = _collect_model(baseline_slug, seeds)
    if baseline_df.empty:
        raise SystemExit("missing SASRec-ID baseline per_user files")
    baseline_df = baseline_df.merge(seg[["uid", "segment"]], on="uid", how="left")
    baseline_means = (
        baseline_df.groupby(["split", "segment"], observed=True)[["recall", "ndcg"]]
        .mean()
        .rename(columns={"recall": "base_recall", "ndcg": "base_ndcg"})
        .reset_index()
    )

    for slug, name in MODELS:
        pooled = _collect_model(slug, seeds)
        if pooled.empty:
            continue
        pooled = pooled.merge(seg[["uid", "segment"]], on="uid", how="left")
        missing_seg = pooled["segment"].isna().sum()
        if missing_seg:
            print(f"[warn] {name}: {missing_seg} user rows have no segment assignment")
        for split in splits:
            part = pooled[pooled["split"] == split]
            if part.empty:
                continue
            grouped = part.groupby("segment", observed=True)
            for seg_label, g in grouped:
                per_seed = g.groupby("seed")[["recall", "ndcg"]].mean()
                row = {
                    "model": name,
                    "slug": slug,
                    "split": split,
                    "segment": str(seg_label),
                    "n_users": int(g["uid"].nunique()),
                    "n_pairs": int(len(g)),
                    "recall_mean": float(per_seed["recall"].mean()),
                    "recall_std": float(per_seed["recall"].std(ddof=1)) if len(per_seed) > 1 else float("nan"),
                    "ndcg_mean": float(per_seed["ndcg"].mean()),
                    "ndcg_std": float(per_seed["ndcg"].std(ddof=1)) if len(per_seed) > 1 else float("nan"),
                }
                rows.append(row)

    table = pd.DataFrame(rows)
    merged = table.merge(baseline_means.astype({"segment": str}), on=["split", "segment"], how="left")
    merged["delta_recall"] = merged["recall_mean"] - merged["base_recall"]
    merged["delta_ndcg"] = merged["ndcg_mean"] - merged["base_ndcg"]
    merged["delta_recall_pct"] = 100.0 * merged["delta_recall"] / merged["base_recall"]
    merged["delta_ndcg_pct"] = 100.0 * merged["delta_ndcg"] / merged["base_ndcg"]
    merged = merged.drop(columns=["base_recall", "base_ndcg"])
    return merged


def _paired_wilcoxon_by_segment(
    a_pooled: pd.DataFrame,
    b_pooled: pd.DataFrame,
    split: str,
) -> list[dict]:
    """Run Wilcoxon signed-rank per segment × metric on (seed, uid) pairs."""
    a = a_pooled[a_pooled["split"] == split].set_index(["seed", "uid"])
    b = b_pooled[b_pooled["split"] == split].set_index(["seed", "uid"])
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return []
    a = a.loc[common]
    b = b.loc[common]
    seg_col = a["segment"]
    records = []
    for seg_label in seg_col.dropna().unique():
        mask = seg_col == seg_label
        for metric in ("recall", "ndcg"):
            xa = a.loc[mask, metric].to_numpy()
            xb = b.loc[mask, metric].to_numpy()
            diff = xa - xb
            non_zero = diff[diff != 0]
            if len(non_zero) == 0:
                records.append(
                    {
                        "segment": str(seg_label),
                        "metric": f"{metric}@10",
                        "n_pairs": int(len(diff)),
                        "n_nonzero": 0,
                        "mean_delta": float(diff.mean()),
                        "W": float("nan"),
                        "p_value": float("nan"),
                    }
                )
                continue
            w, p = wilcoxon(xa, xb, alternative="greater")
            records.append(
                {
                    "segment": str(seg_label),
                    "metric": f"{metric}@10",
                    "n_pairs": int(len(diff)),
                    "n_nonzero": int(len(non_zero)),
                    "mean_delta": float(diff.mean()),
                    "W": float(w),
                    "p_value": float(p),
                }
            )
    return records


def _run_stats(
    seg: pd.DataFrame,
    seeds: list[int],
    split: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    for pair_id, desc, a_slug, b_slug, alt in PAIRS:
        a = _collect_model(a_slug, seeds)
        b = _collect_model(b_slug, seeds)
        if a.empty or b.empty:
            print(f"[skip] {pair_id}: missing runs ({a_slug} or {b_slug})")
            continue
        a = a.merge(seg[["uid", "segment"]], on="uid", how="left")
        b = b.merge(seg[["uid", "segment"]], on="uid", how="left")
        records = _paired_wilcoxon_by_segment(a, b, split)
        for rec in records:
            rows.append({"pair": pair_id, "description": desc, "alternative": alt, "split": split, **rec})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    n_tests = len(df)
    df["p_bonferroni"] = (df["p_value"] * n_tests).clip(upper=1.0)
    df["reject_at_0.05_raw"] = df["p_value"] < 0.05
    df["reject_at_0.05_bonf"] = df["p_bonferroni"] < 0.05
    df["n_tests"] = n_tests
    return df


def _plot_segment_deltas(descr: pd.DataFrame, bounds: dict, out_path: Path) -> None:
    """Horizontal bar plot: Δ NDCG@10 vs SASRec-ID per (segment, model), test split."""
    plot_models = [
        "Fusion-3.1 real (init=0.5)",
        "Fusion-3.1 permuted (init=0.5)",
        "Fusion-3.2 frozen z_q",
        "Fusion-3.1 PCA k=12",
    ]
    df = descr[(descr["split"] == "test") & (descr["model"].isin(plot_models))].copy()
    if df.empty:
        print("[plot] no test rows for plotting")
        return
    segments = bounds["labels"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, metric_col, title in (
        (axes[0], "delta_ndcg", "Δ NDCG@10 vs SASRec-ID"),
        (axes[1], "delta_recall", "Δ Recall@10 vs SASRec-ID"),
    ):
        width = 0.2
        y_pos = np.arange(len(segments))
        for i, model in enumerate(plot_models):
            sub = (
                df[df["model"] == model]
                .set_index("segment")
                .reindex(segments)
            )
            vals = sub[metric_col].fillna(0.0).to_numpy()
            ax.barh(y_pos + (i - 1.5) * width, vals, height=width, label=model)
        ax.axvline(0, color="k", linewidth=0.6)
        ax.set_yticks(y_pos, segments)
        ax.set_title(title)
        ax.set_xlabel(metric_col)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_ylabel("history-length segment")
    axes[1].legend(
        loc="lower right", fontsize=8, frameon=True
    )
    edge_low, edge_high = bounds["boundaries"]
    fig.suptitle(
        f"Segment analysis by history length (test) "
        f"— edges at {edge_low} / {edge_high} interactions",
        fontsize=11,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    args = parser.parse_args()

    bounds = _load_boundaries()
    print("Pre-registered history-length segments:")
    print(f"  percentiles = {bounds['percentiles']}")
    print(f"  boundaries  = {bounds['boundaries']}")
    print(f"  labels      = {bounds['labels']}")
    print(f"  group sizes (from metadata) = {bounds['sizes']}")

    hist_len = _compute_hist_len()
    seg = _assign_segment(hist_len, bounds["boundaries"], bounds["labels"])
    observed_sizes = seg["segment"].value_counts().reindex(bounds["labels"]).fillna(0).astype(int).to_dict()
    print(f"  group sizes (observed on 8815 train users) = {observed_sizes}")

    descr = _descriptive_table(seg, args.seeds, splits=tuple(args.splits))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    descr_path = RESULTS_DIR / "segment_by_history_length.csv"
    descr.to_csv(descr_path, index=False)
    print(f"\nwrote {descr_path}  (rows: {len(descr)})")

    _plot_segment_deltas(descr, bounds, out_path=RESULTS_DIR / "segment_by_history_length.png")

    pd.set_option("display.width", 180)
    pd.set_option("display.max_colwidth", 40)
    print("\n=== descriptive table (test, segment × model) ===")
    view_cols = [
        "model", "segment", "n_users",
        "ndcg_mean", "ndcg_std", "delta_ndcg", "delta_ndcg_pct",
        "recall_mean", "delta_recall",
    ]
    view = descr[descr["split"] == "test"][view_cols].sort_values(["segment", "model"])
    if not view.empty:
        print(view.to_string(index=False))

    for split in args.splits:
        stats = _run_stats(seg, args.seeds, split)
        if stats.empty:
            continue
        out_path = RESULTS_DIR / f"stats_segment_wilcoxon_{split}.csv"
        stats.to_csv(out_path, index=False)
        print(f"\nwrote {out_path}  (rows: {len(stats)})")
        cols = [
            "pair", "description", "segment", "metric",
            "n_pairs", "mean_delta", "p_value", "p_bonferroni",
            "reject_at_0.05_raw", "reject_at_0.05_bonf",
        ]
        print(f"\n=== Wilcoxon by segment ({split}) ===")
        print(stats[cols].to_string(index=False))


if __name__ == "__main__":
    main()
