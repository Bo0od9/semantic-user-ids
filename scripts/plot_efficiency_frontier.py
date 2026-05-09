"""Efficiency-frontier figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from src.data.paths import RESULTS_DIR  # noqa: E402

FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True, parents=True)

PRIMARY_GENERATORS = (
    "global_pop",
    "hsk_prefix3_distinct_real",
    "continuous_knn",
    "compat_prefix_pop_real",
)
CONTROL_GENERATORS = (
    "compat_prefix_pop_compat_permuted_user",
    "compat_prefix_pop_compat_permuted_item",
    "compat_prefix_pop_compat_random_hash_item",
    "compat_prefix_pop_compat_random_hash_user",
)

GEN_DISPLAY = {
    "global_pop": "MostPop (global)",
    "hsk_prefix3_distinct_real": "HSK prefix3 (real, P1)",
    "continuous_knn": "continuous kNN (upper ref)",
    "compat_prefix_pop_real": "compat-prefix (real)",
    "compat_prefix_pop_compat_permuted_user": "compat (permuted user)",
    "compat_prefix_pop_compat_permuted_item": "compat (permuted item)",
    "compat_prefix_pop_compat_random_hash_item": "compat (random hash item)",
    "compat_prefix_pop_compat_random_hash_user": "compat (random hash user)",
}

GEN_STYLE = {
    "global_pop": dict(color="#888888", linestyle="--", marker="o"),
    "hsk_prefix3_distinct_real": dict(color="#1f77b4", linestyle="-", marker="s"),
    "continuous_knn": dict(color="#2ca02c", linestyle=":", marker="^"),
    "compat_prefix_pop_real": dict(color="#d62728", linestyle="-", marker="D", linewidth=2.5),
    "compat_prefix_pop_compat_permuted_user": dict(color="#d62728", linestyle="--", marker="x", alpha=0.5),
    "compat_prefix_pop_compat_permuted_item": dict(color="#ff7f0e", linestyle="--", marker="x", alpha=0.5),
    "compat_prefix_pop_compat_random_hash_item": dict(color="#9467bd", linestyle="--", marker="x", alpha=0.5),
    "compat_prefix_pop_compat_random_hash_user": dict(color="#8c564b", linestyle="--", marker="x", alpha=0.5),
}


def _full_catalog_ref(seeds: list[int]) -> float:
    vals = []
    for seed in seeds:
        path = REPO_ROOT / "saved" / f"sasrec_id_seed{seed}" / "metrics.json"
        if path.exists():
            d = json.load(open(path))
            vals.append(float(d["test"]["ndcg"]["10"]))
    return sum(vals) / len(vals) if vals else 0.0


def _plot_metric(
    df: pl.DataFrame,
    metric_mean_col: str,
    metric_std_col: str | None,
    ylabel: str,
    title: str,
    path: Path,
    *,
    full_catalog_line: float | None = None,
    show_controls: bool = True,
    log_x: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    gens = list(PRIMARY_GENERATORS) + (list(CONTROL_GENERATORS) if show_controls else [])
    for gen in gens:
        sub = df.filter(pl.col("generator") == gen).sort("M")
        if sub.is_empty():
            continue
        Ms = sub["M"].to_numpy()
        means = sub[metric_mean_col].to_numpy()
        style = GEN_STYLE.get(gen, {})
        ax.plot(Ms, means, label=GEN_DISPLAY.get(gen, gen), **style)
        if metric_std_col and metric_std_col in sub.columns:
            stds = sub[metric_std_col].to_numpy()
            ax.fill_between(
                Ms, means - stds, means + stds,
                color=style.get("color", "gray"), alpha=0.12,
            )
    if full_catalog_line is not None:
        ax.axhline(
            y=full_catalog_line, color="black", linestyle=":",
            linewidth=1.2, label=f"full-catalog SASRec-ID ({full_catalog_line:.4f})",
        )
        ax.axhline(
            y=full_catalog_line * 0.95, color="black", linestyle="-.",
            linewidth=0.8, alpha=0.6, label=f"95% threshold ({full_catalog_line * 0.95:.4f})",
        )
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel("M (candidates per user)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument(
        "--src", type=str, default=None,
        help=(
            "Aggregated CSV filename inside results/. Recommended: "
            "compat_candidate_generation_keep_seen.csv or _exclude_seen.csv "
            "(unified Block C+ outputs). Default = legacy "
            "compat_candidate_generation.csv (requires "
            "--allow-legacy-default-source)."
        ),
    )
    ap.add_argument(
        "--allow-legacy-default-source",
        action="store_true",
        help="Permit plotting from legacy mixed-policy CSV (pre Block C+).",
    )
    args = ap.parse_args()

    if args.src is None:
        if not args.allow_legacy_default_source:
            print(
                "ERROR: default --src targets legacy "
                "compat_candidate_generation.csv (pre Block C+ mixed-policy). "
                "Pass --src compat_candidate_generation_keep_seen.csv "
                "(or _exclude_seen.csv) for unified figures, or "
                "--allow-legacy-default-source if you understand the risk.",
                file=sys.stderr,
            )
            sys.exit(2)
        src = RESULTS_DIR / "compat_candidate_generation.csv"
    else:
        src = RESULTS_DIR / args.src
    if not src.exists():
        raise FileNotFoundError(f"missing {src}; run aggregate_efficiency_frontier first")
    df = pl.read_csv(src).filter(pl.col("split") == args.split)
    print(f"loaded {df.shape} from {src}")

    full_ref = _full_catalog_ref(args.seeds)
    print(f"full-catalog SASRec-ID NDCG@10 (mean across seeds) = {full_ref:.4f}")

    _plot_metric(
        df, "rerank_ndcg@10_mean", "rerank_ndcg@10_std",
        ylabel="NDCG@10 (after SASRec-ID rerank)",
        title="Quality vs candidate budget (test)",
        path=FIG_DIR / "quality_vs_candidates_ndcg10.png",
        full_catalog_line=full_ref,
    )
    _plot_metric(
        df, "candidate_recall@M_mean", "candidate_recall@M_std",
        ylabel="candidate_recall@M",
        title="Candidate recall vs M (test)",
        path=FIG_DIR / "candidate_recall_vs_M.png",
    )
    _plot_metric(
        df, "long_tail_recall@10_mean", "long_tail_recall@10_std",
        ylabel="long_tail_recall@10 (bottom-25% by pop)",
        title="Tail recall vs M (test)",
        path=FIG_DIR / "tail_recall_vs_M.png",
    )
    _plot_metric(
        df, "rerank_coverage@10_mean", "rerank_coverage@10_std",
        ylabel="item_coverage@10",
        title="Coverage vs M (test)",
        path=FIG_DIR / "coverage_vs_M.png",
    )
    _plot_metric(
        df, "novelty@10_mean", "novelty@10_std",
        ylabel="novelty@10 (= -mean log10 popularity)",
        title="Novelty vs M (test)",
        path=FIG_DIR / "novelty_vs_M.png",
    )


if __name__ == "__main__":
    main()
