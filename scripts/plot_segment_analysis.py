"""Segment-analysis figures."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.paths import RESULTS_DIR  # noqa: E402

FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True, parents=True)


SEGMENT_ORDER = [
    ("history_length_segment", ["low_history", "mid_history", "high_history"]),
    ("mainstreamness_segment", ["mainstreamness_low", "mainstreamness_mid", "mainstreamness_high"]),
    (
        "semantic_stability_segment",
        ["semantic_stability_unstable", "semantic_stability_stable"],
    ),
    ("tailness_segment", ["tailness_low", "tailness_mid", "tailness_high"]),
    ("taste_entropy_segment", ["taste_entropy_low", "taste_entropy_mid", "taste_entropy_high"]),
    ("repeatness_segment", ["repeatness_low", "repeatness_mid", "repeatness_high"]),
]

METHOD_PAIRS = [
    ("R1_compat_reranker", "R1: compat reranker\n(vs stats_only)"),
    ("R2_compat_candgen", "R2: compat cand-gen\n(vs global_pop)"),
    ("R3_compat_vs_hsk_prefix3", "R3: compat cand-gen\n(vs hsk_prefix3)"),
]


def _build_heatmap_matrix(desc: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    """Aggregate desc rows: mean across seeds for each (method, segment)."""
    rows: list[str] = []
    for _, labels in SEGMENT_ORDER:
        rows.extend(labels)

    cols = [pair_id for pair_id, _ in METHOD_PAIRS]
    matrix = np.full((len(rows), len(cols)), np.nan)

    sub = desc[desc["metric"] == "ndcg"]

    for i, segment_label in enumerate(rows):
        for j, (pair_id, _) in enumerate(METHOD_PAIRS):
            df = sub[
                (sub["segment_label"] == segment_label)
                & (sub["method_pair"] == pair_id)
            ]
            if len(df) == 0:
                continue
            matrix[i, j] = df["mean_delta"].mean()
    return matrix, rows, cols


def _significance_marks(stats: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Map (method_pair, segment_label) → '*' if Holm-7 rejected."""
    out: dict[tuple[str, str], str] = {}
    primary = stats[stats["family"] == "primary_h4"]
    for _, row in primary.iterrows():
        name = row["name"]
        if "H4a" in name:
            out[("R1_compat_reranker", "low_history")] = "*"
        elif "H4b" in name:
            out[("R1_compat_reranker", "mainstreamness_low")] = "*"
        elif "H4c" in name:
            out[("R1_compat_reranker", "semantic_stability_unstable")] = "*"
        elif "H4d" in name:
            out[("R2_compat_candgen", "low_history")] = "*"
        elif "H4e" in name:
            out[("R2_compat_candgen", "mainstreamness_low")] = "*"
        elif "H4f" in name:
            out[("R2_compat_candgen", "semantic_stability_unstable")] = "*"
    keep: dict[tuple[str, str], str] = {}
    for _, row in primary.iterrows():
        name = row["name"]
        seg = None
        method = None
        if "H4a" in name:
            method, seg = "R1_compat_reranker", "low_history"
        elif "H4b" in name:
            method, seg = "R1_compat_reranker", "mainstreamness_low"
        elif "H4c" in name:
            method, seg = "R1_compat_reranker", "semantic_stability_unstable"
        elif "H4d" in name:
            method, seg = "R2_compat_candgen", "low_history"
        elif "H4e" in name:
            method, seg = "R2_compat_candgen", "mainstreamness_low"
        elif "H4f" in name:
            method, seg = "R2_compat_candgen", "semantic_stability_unstable"
        if method is None:
            continue
        if row["reject"] and row["mean_delta"] > 0:
            keep[(method, seg)] = "*"
    return keep


def plot_heatmap() -> None:
    """Heatmap of mean Δ NDCG@10 across all (segment × method-pair)."""
    desc = pd.read_csv(RESULTS_DIR / "segment_semantic_methods.csv")
    stats = pd.read_csv(RESULTS_DIR / "stats_segment_semantic_methods.csv")
    matrix, rows, cols = _build_heatmap_matrix(desc)
    sig = _significance_marks(stats)

    fig, ax = plt.subplots(figsize=(8.5, 9.0))
    vmax = max(abs(np.nanmin(matrix)), abs(np.nanmax(matrix)))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([m[1] for m in METHOD_PAIRS], rotation=0, ha="center", fontsize=9)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(rows, fontsize=9)

    for i, segment_label in enumerate(rows):
        for j, (pair_id, _) in enumerate(METHOD_PAIRS):
            v = matrix[i, j]
            if np.isnan(v):
                continue
            star = sig.get((pair_id, segment_label), "")
            txt = f"{v:+.3f}{star}"
            colour = "white" if abs(v) > vmax * 0.5 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=colour, fontsize=8)

    cum = 0
    for _, labels in SEGMENT_ORDER:
        cum += len(labels)
        if cum < len(rows):
            ax.axhline(y=cum - 0.5, color="black", linewidth=0.8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Δ NDCG@10 (treatment − baseline, multi-seed mean)")
    ax.set_title(
        "Sprint 4 — segment Δ NDCG@10 heatmap\n"
        "* = primary cell with p_adj_holm7 < 0.05 and Δ > 0",
        fontsize=10,
    )
    plt.tight_layout()
    out = FIG_DIR / "segment_delta_heatmap_ndcg.png"
    plt.savefig(out, dpi=150)
    print(f"Wrote {out}")
    plt.close(fig)


def plot_diversity_bars() -> None:
    """Cohort-level beyond-accuracy bars at M=1000 across method-pairs."""
    div = pd.read_csv(RESULTS_DIR / "diversity_coverage.csv")
    metrics = (
        ("rerank_ndcg10", "NDCG@10"),
        ("rerank_coverage10", "item_coverage@10"),
        ("long_tail_recall10", "long_tail_recall@10"),
        ("novelty10", "novelty@10"),
        ("intra_list_diversity10", "intra_list_diversity@10"),
        ("gini10", "gini@10"),
    )
    generators = ["global_pop", "hsk_prefix3_distinct_real", "continuous_knn", "compat_prefix_pop_real"]
    colours = {
        "global_pop": "#888888",
        "hsk_prefix3_distinct_real": "#1f77b4",
        "continuous_knn": "#2ca02c",
        "compat_prefix_pop_real": "#d62728",
    }

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes = axes.flatten()
    for ax, (col, label) in zip(axes, metrics, strict=True):
        means: list[float] = []
        stds: list[float] = []
        for g in generators:
            sub = div[div["generator"] == g]
            means.append(float(sub[col].mean()))
            stds.append(float(sub[col].std()))
        x = np.arange(len(generators))
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            color=[colours[g] for g in generators],
            edgecolor="black",
        )
        ax.set_xticks(x)
        ax.set_xticklabels([g.replace("_", "\n") for g in generators], rotation=0, fontsize=7)
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        for bar, mean in zip(bars, means, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    fig.suptitle(
        "Sprint 4 — cohort-level beyond-accuracy at M=1000 (test, multi-seed mean ± std)",
        fontsize=11,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out = FIG_DIR / "diversity_radar.png"
    plt.savefig(out, dpi=150)
    print(f"Wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    plot_heatmap()
    plot_diversity_bars()
