"""Compare fusion results: RK-Means vs RQ-VAE."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from src.data import SAVED_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESEARCH_ROOT = REPO_ROOT / "research" / "rkmeans"
RK_SAVED = RESEARCH_ROOT / "saved"
RESULTS = RESEARCH_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 43, 44)
VARIANTS = ("real", "permuted")
METRIC_TRIPLETS: list[tuple[str, int]] = [
    ("ndcg", 10), ("ndcg", 100),
    ("recall", 10), ("recall", 100),
    ("hitrate", 10), ("coverage", 10),
]


def _load_one(run_dir: Path) -> dict[tuple[str, str], float]:
    """Flat read of metrics.json into ``{(split, 'metric@k'): value}``."""
    mpath = run_dir / "metrics.json"
    if not mpath.exists():
        return {}
    m = json.loads(mpath.read_text())
    out: dict[tuple[str, str], float] = {}
    for split in ("val", "test"):
        if split not in m:
            continue
        for metric_name, k in METRIC_TRIPLETS:
            per_k = m[split].get(metric_name, {})
            if str(k) in per_k:
                out[(split, f"{metric_name}@{k}")] = float(per_k[str(k)])
            elif k in per_k:
                out[(split, f"{metric_name}@{k}")] = float(per_k[k])
    return out


def _collect() -> list[dict]:
    rows: list[dict] = []
    sources = [
        ("rqvae", SAVED_DIR, "fusion_3_1_{variant}_seed{seed}"),
        ("rkmeans", RK_SAVED, "fusion_3_1_rkmeans_{variant}_seed{seed}"),
    ]
    for tokenizer, base, template in sources:
        for variant in VARIANTS:
            for seed in SEEDS:
                run_dir = base / template.format(variant=variant, seed=seed)
                metrics = _load_one(run_dir)
                if not metrics:
                    logger.warning(f"нет metrics.json: {run_dir}")
                    continue
                for (split, mkey), val in metrics.items():
                    rows.append({
                        "tokenizer": tokenizer,
                        "variant": variant,
                        "seed": seed,
                        "split": split,
                        "metric": mkey,
                        "value": val,
                    })
    return rows


def _summary(flat: pl.DataFrame) -> pl.DataFrame:
    """Mean and std across seeds for every ``(tokenizer, variant, split, metric)``."""
    return (
        flat.group_by(["tokenizer", "variant", "split", "metric"])
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").std(ddof=1).alias("std"),
            pl.len().alias("n_seeds"),
        )
        .sort(["split", "metric", "tokenizer", "variant"])
    )


def _real_vs_perm(flat: pl.DataFrame) -> pl.DataFrame:
    """``Delta(real - permuted)`` per seed, then mean and std."""
    real = flat.filter(pl.col("variant") == "real").rename({"value": "real"})
    perm = flat.filter(pl.col("variant") == "permuted").rename({"value": "permuted"})
    joined = real.drop("variant").join(
        perm.drop("variant"),
        on=["tokenizer", "seed", "split", "metric"],
        how="inner",
    )
    joined = joined.with_columns((pl.col("real") - pl.col("permuted")).alias("delta"))
    return (
        joined.group_by(["tokenizer", "split", "metric"])
        .agg(
            pl.col("delta").mean().alias("delta_mean"),
            pl.col("delta").std(ddof=1).alias("delta_std"),
            pl.col("real").mean().alias("real_mean"),
            pl.col("permuted").mean().alias("permuted_mean"),
            pl.len().alias("n_seeds"),
        )
        .sort(["split", "metric", "tokenizer"])
    )


def _markdown(summary: pl.DataFrame, rvp: pl.DataFrame) -> str:
    lines: list[str] = []
    for split in ("val", "test"):
        sub = summary.filter(
            (pl.col("split") == split) & pl.col("metric").is_in(["ndcg@10", "recall@10", "ndcg@100", "recall@100"])
        ).sort(["metric", "tokenizer", "variant"])
        if sub.height == 0:
            continue
        lines.append(f"### {split.upper()} (mean ± std по 3 сидам)")
        lines.append("")
        lines.append("| metric | tokenizer | variant | value |")
        lines.append("|---|---|---|---|")
        for r in sub.iter_rows(named=True):
            lines.append(
                f"| {r['metric']} | {r['tokenizer']} | {r['variant']} | "
                f"{r['mean']:.4f} ± {r['std'] if r['std'] is not None else 0:.4f} |"
            )
        lines.append("")
        delta_sub = rvp.filter(
            (pl.col("split") == split) & pl.col("metric").is_in(["ndcg@10", "recall@10"])
        ).sort(["metric", "tokenizer"])
        if delta_sub.height > 0:
            lines.append(f"### {split.upper()} — Δ(real − permuted)")
            lines.append("")
            lines.append("| metric | tokenizer | real | permuted | Δ (mean ± std) |")
            lines.append("|---|---|---|---|---|")
            for r in delta_sub.iter_rows(named=True):
                lines.append(
                    f"| {r['metric']} | {r['tokenizer']} | {r['real_mean']:.4f} | "
                    f"{r['permuted_mean']:.4f} | "
                    f"{r['delta_mean']:+.4f} ± {r['delta_std'] if r['delta_std'] is not None else 0:.4f} |"
                )
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    rows = _collect()
    if not rows:
        logger.warning("нет данных — все metrics.json отсутствуют")
        return
    flat = pl.DataFrame(rows)
    flat.write_csv(RESULTS / "fusion_rkmeans_vs_rqvae.csv")
    logger.info(f"flat → {RESULTS / 'fusion_rkmeans_vs_rqvae.csv'}")

    summary = _summary(flat)
    summary.write_csv(RESULTS / "fusion_rkmeans_vs_rqvae_summary.csv")

    rvp = _real_vs_perm(flat)
    rvp.write_csv(RESULTS / "fusion_rkmeans_vs_rqvae_real_vs_perm.csv")

    (RESULTS / "fusion_rkmeans_vs_rqvae.md").write_text(
        _markdown(summary, rvp) + "\n", encoding="utf-8"
    )

    print()
    print("=== Fusion §3.1: real vs permuted (val/ndcg@10) ===")
    val = rvp.filter((pl.col("split") == "val") & (pl.col("metric") == "ndcg@10"))
    with pl.Config(tbl_rows=20, tbl_cols=20, float_precision=5):
        print(val)

    print()
    print("=== Fusion §3.1: real vs permuted (test/ndcg@10) ===")
    test = rvp.filter((pl.col("split") == "test") & (pl.col("metric") == "ndcg@10"))
    with pl.Config(tbl_rows=20, tbl_cols=20, float_precision=5):
        print(test)


if __name__ == "__main__":
    main()
