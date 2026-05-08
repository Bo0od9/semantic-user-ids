"""Aggregate RQ-VAE runs and reconstruction diagnostics."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.data import PCA_DIR, RESULTS_DIR, SAVED_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


_PATTERN = re.compile(r"^rqvae_D(\d+)_K(\d+)_seed(\d+)$")


def _discover_runs() -> list[tuple[int, int, int, Path]]:
    out: list[tuple[int, int, int, Path]] = []
    for p in sorted(SAVED_DIR.glob("rqvae_D*_K*_seed*")):
        m = _PATTERN.match(p.name)
        if not m:
            continue
        if not (p / "metrics.json").exists():
            continue
        out.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), p))
    return out


def _flat_rows(runs: list[tuple[int, int, int, Path]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for D, K, seed, run_dir in runs:
        with open(run_dir / "metrics.json", encoding="utf-8") as f:
            m = json.load(f)
        bits = D * int(np.log2(K))
        for split in ("train", "val", "test"):
            if split not in m:
                continue
            sm = m[split]
            rows.append({
                "D": D, "K": K, "seed": seed, "bits": bits, "split": split,
                "recon_mse": float(sm["recon_mse"]),
                "code_entropy_mean": float(np.mean(sm["code_entropy_per_level"])),
                "code_entropy_min": float(np.min(sm["code_entropy_per_level"])),
                "n_users": int(sm["n_users"]),
            })
        for lvl, u in enumerate(m["utilization"]):
            rows.append({
                "D": D, "K": K, "seed": seed, "bits": bits, "split": "_util",
                "level": lvl, "utilization": float(u),
            })
    return rows


def _summary(flat: pl.DataFrame) -> pl.DataFrame:
    metric_rows = flat.filter(pl.col("split").is_in(["train", "val", "test"]))
    return (
        metric_rows.group_by(["D", "K", "bits", "split"])
        .agg(
            pl.col("recon_mse").mean().alias("recon_mse_mean"),
            pl.col("recon_mse").std(ddof=1).alias("recon_mse_std"),
            pl.col("code_entropy_mean").mean().alias("code_entropy_mean_avg"),
            pl.col("code_entropy_min").mean().alias("code_entropy_min_avg"),
            pl.len().alias("n_seeds"),
        )
        .sort(["bits", "D", "K", "split"])
    )


def _pca_comparison(summary: pl.DataFrame) -> pl.DataFrame:
    """For each RQ-VAE config, find PCA-k giving comparable val recon MSE."""
    pca_path = PCA_DIR / "pca_on_sasrec_content_seed42_mean" / "reconstruction_errors.json"
    if not pca_path.exists():
        logger.warning(f"PCA reference not found at {pca_path}; skipping comparison")
        return pl.DataFrame()
    pca = json.loads(pca_path.read_text(encoding="utf-8"))
    pca_val = pca["val"]
    ks_sorted = sorted(int(k) for k in pca_val.keys())
    pca_curve = [(k, float(pca_val[str(k)]["mse_per_element"])) for k in ks_sorted]

    def _nearest_k(rqvae_mse: float) -> tuple[int | None, int | None, float, float]:
        below_k, below_mse = None, float("inf")
        above_k, above_mse = None, float("inf")
        for k, mse in pca_curve:
            if mse >= rqvae_mse and (above_k is None or mse < above_mse):
                above_k, above_mse = k, mse
            if mse <= rqvae_mse and (below_k is None or mse > below_mse):
                below_k, below_mse = k, mse
        return below_k, above_k, below_mse, above_mse

    rows: list[dict[str, object]] = []
    for r in summary.filter(pl.col("split") == "val").iter_rows(named=True):
        rqvae_mse = float(r["recon_mse_mean"])
        below_k, above_k, below_mse, above_mse = _nearest_k(rqvae_mse)
        rows.append({
            "D": r["D"], "K": r["K"], "bits": r["bits"],
            "rqvae_val_mse": rqvae_mse,
            "pca_k_below": below_k, "pca_mse_below": below_mse,
            "pca_k_above": above_k, "pca_mse_above": above_mse,
        })
    return pl.DataFrame(rows).sort("bits")


def _analysis_rows(runs: list[tuple[int, int, int, Path]]) -> tuple[list[dict], list[dict]]:
    """Per-row diagnostics plus prefix table from analysis.json."""
    main_rows: list[dict[str, object]] = []
    prefix_rows: list[dict[str, object]] = []
    for D, K, seed, run_dir in runs:
        apath = run_dir / "analysis.json"
        if not apath.exists():
            continue
        with open(apath, encoding="utf-8") as f:
            a = json.load(f)
        for split, body in a.get("splits", {}).items():
            rec = body.get("reconstruction", {})
            contrib = body.get("level_contributions", {})
            coll = body.get("collisions", {})
            neigh = body.get("neighbor_overlap", {})
            main_rows.append({
                "D": D, "K": K, "seed": seed, "split": split,
                "mean_cos_z_zq": rec.get("mean_cos_z_zq"),
                "median_cos_z_zq": rec.get("median_cos_z_zq"),
                "mean_l2_z_zq": rec.get("mean_l2_z_zq"),
                "recon_mse": rec.get("recon_mse"),
                "energy_captured_ratio": contrib.get("energy_captured_ratio"),
                "unique_ratio": coll.get("unique_ratio"),
                "collision_rate": coll.get("collision_rate"),
                "neighbor_overlap_10": neigh.get("overlap@10"),
                "neighbor_overlap_50": neigh.get("overlap@50"),
                "n_resets_total": (a.get("train_resets") or {}).get("n_resets_total"),
            })
            for pr in body.get("prefix", []):
                prefix_rows.append({
                    "D": D, "K": K, "seed": seed, "split": split,
                    "k": pr["k"],
                    "n_groups": pr["n_groups"],
                    "mean_group_size": pr["mean_group_size"],
                    "median_group_size": pr["median_group_size"],
                    "min_group_size": pr["min_group_size"],
                    "max_group_size": pr["max_group_size"],
                    "pct_singletons": pr["pct_singletons"],
                    "pct_groups_ge_5": pr["pct_groups_ge_5"],
                })
    return main_rows, prefix_rows


_ANALYSIS_SEED_AGG_COLS: tuple[str, ...] = (
    "mean_cos_z_zq",
    "median_cos_z_zq",
    "mean_l2_z_zq",
    "recon_mse",
    "energy_captured_ratio",
    "unique_ratio",
    "collision_rate",
    "neighbor_overlap_10",
    "neighbor_overlap_50",
)


def _analysis_summary(main: pl.DataFrame) -> pl.DataFrame:
    """Mean and std across seeds for key diagnostic metrics."""
    aggs: list[pl.Expr] = []
    for col in _ANALYSIS_SEED_AGG_COLS:
        if col not in main.columns:
            continue
        aggs.append(pl.col(col).mean().alias(f"{col}_mean"))
        aggs.append(pl.col(col).std(ddof=1).alias(f"{col}_std"))
    aggs.append(pl.len().alias("n_seeds"))
    return main.group_by(["D", "K", "split"]).agg(aggs).sort(["D", "K", "split"])


def _seed_stability_rows() -> list[dict[str, object]]:
    """Collect seed-stability summaries from ``saved/seed_stability_*.json``."""
    rows: list[dict[str, object]] = []
    for p in sorted(SAVED_DIR.glob("seed_stability_*.json")):
        with open(p, encoding="utf-8") as f:
            s = json.load(f)
        D = int(s["D"])
        K_list = s["K_per_level"]
        K_tag = str(K_list[0]) if all(k == K_list[0] for k in K_list) else "-".join(str(k) for k in K_list)
        for split, body in s["splits"].items():
            rows.append({
                "D": D, "K_tag": K_tag, "split": split,
                "seeds": ",".join(str(x) for x in body["seeds"]),
                "n_users_common": body["n_users_common"],
                "full_code_match_rate": body["full_code_match_rate"],
                "per_level_match_rate": ",".join(f"{x:.4f}" for x in body["per_level_match_rate"]),
                "mean_cos_zq": body.get("mean_cos_zq"),
            })
    return rows


def main() -> None:
    runs = _discover_runs()
    if not runs:
        logger.warning("no rqvae runs discovered")
        return
    logger.info(f"discovered {len(runs)} runs across "
                f"{len({(D, K) for D, K, _, _ in runs})} (D, K) configs")

    flat_rows = _flat_rows(runs)
    flat = pl.DataFrame(flat_rows)
    flat.write_csv(RESULTS_DIR / "rqvae.csv")
    logger.info(f"flat → {RESULTS_DIR / 'rqvae.csv'}")

    summary = _summary(flat)
    summary.write_csv(RESULTS_DIR / "rqvae_summary.csv")
    logger.info(f"summary → {RESULTS_DIR / 'rqvae_summary.csv'}")

    pca_cmp = _pca_comparison(summary)
    if pca_cmp.height > 0:
        pca_cmp.write_csv(RESULTS_DIR / "rqvae_pca_comparison.csv")
        logger.info(f"pca comparison → {RESULTS_DIR / 'rqvae_pca_comparison.csv'}")

    a_main_rows, a_prefix_rows = _analysis_rows(runs)
    if a_main_rows:
        a_main = pl.DataFrame(a_main_rows)
        a_main.write_csv(RESULTS_DIR / "rqvae_analysis.csv")
        logger.info(f"analysis → {RESULTS_DIR / 'rqvae_analysis.csv'}")
        a_summary = _analysis_summary(a_main)
        a_summary.write_csv(RESULTS_DIR / "rqvae_analysis_summary.csv")
        logger.info(f"analysis summary → {RESULTS_DIR / 'rqvae_analysis_summary.csv'}")
        if a_prefix_rows:
            pl.DataFrame(a_prefix_rows).write_csv(RESULTS_DIR / "rqvae_prefix_stats.csv")
            logger.info(f"prefix stats → {RESULTS_DIR / 'rqvae_prefix_stats.csv'}")
    else:
        logger.info("no analysis.json found in any run — skipping analysis CSVs")

    stab_rows = _seed_stability_rows()
    if stab_rows:
        pl.DataFrame(stab_rows).write_csv(RESULTS_DIR / "rqvae_seed_stability.csv")
        logger.info(f"seed stability → {RESULTS_DIR / 'rqvae_seed_stability.csv'}")

    print()
    print("=== RQ-VAE summary (val, mean ± std over seeds) ===")
    val = summary.filter(pl.col("split") == "val").sort(["bits", "D", "K"])
    print(f"{'D':>2}  {'K':>5}  {'bits':>5}  {'val_recon_mse':>16}  {'entropy(mean)':>14}  {'entropy(min)':>14}")
    for r in val.iter_rows(named=True):
        print(
            f"{r['D']:>2}  {r['K']:>5}  {r['bits']:>5}  "
            f"{r['recon_mse_mean']:.5f} ± {r['recon_mse_std']:.5f}  "
            f"{r['code_entropy_mean_avg']:>14.3f}  "
            f"{r['code_entropy_min_avg']:>14.3f}"
        )

    if pca_cmp.height > 0:
        print()
        print("=== RQ-VAE val MSE vs nearest PCA k (mean-pooled vectors) ===")
        for r in pca_cmp.iter_rows(named=True):
            below_str = (
                f"k={r['pca_k_below']}({r['pca_mse_below']:.5f})"
                if r["pca_k_below"] is not None else "—"
            )
            above_str = (
                f"k={r['pca_k_above']}({r['pca_mse_above']:.5f})"
                if r["pca_k_above"] is not None else "—"
            )
            print(
                f"  D={r['D']:>2} K={r['K']:>5} ({r['bits']:>2} bits) "
                f"RQ-VAE={r['rqvae_val_mse']:.5f}  PCA below={below_str}  above={above_str}"
            )


if __name__ == "__main__":
    main()
