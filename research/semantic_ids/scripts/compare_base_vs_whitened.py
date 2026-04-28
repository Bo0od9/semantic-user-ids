"""Summary table: base RQ-VAE vs whitened RQ-VAE."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from src.data import SAVED_DIR as MAIN_SAVED  # noqa: E402


RESEARCH_ROOT = REPO_ROOT / "research" / "semantic_ids"
RESEARCH_SAVED = RESEARCH_ROOT / "saved"
RESEARCH_RESULTS = RESEARCH_ROOT / "results"

_PAT_BASE = re.compile(r"^rqvae_D(\d+)_K([\w-]+)_seed(\d+)$")
_PAT_ZCA = re.compile(r"^rqvae_white_D(\d+)_K([\w-]+)_seed(\d+)$")
_PAT_PCA = re.compile(r"^rqvae_whitepca_D(\d+)_K([\w-]+)_seed(\d+)$")


def _rows_for_variant(saved_dir: Path, pattern: re.Pattern[str], variant: str) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(saved_dir.glob("rqvae_*")):
        m = pattern.match(p.name)
        if not m:
            continue
        apath = p / "analysis.json"
        if not apath.exists():
            continue
        D, K_tag, seed = int(m.group(1)), m.group(2), int(m.group(3))
        k_top = int(K_tag.split("-")[0])
        a = json.loads(apath.read_text())
        for split in ("val", "test"):
            if split not in a.get("splits", {}):
                continue
            s = a["splits"][split]
            rec = s["reconstruction"]
            coll = s["collisions"]
            n = s.get("neighbor_overlap", {})
            prefix = s.get("prefix", [])
            pct_sng_k2 = next(
                (p["pct_singletons"] for p in prefix if p["k"] == 2), None
            )
            pct_sng_k3 = next(
                (p["pct_singletons"] for p in prefix if p["k"] == 3), None
            )
            rows.append({
                "variant": variant,
                "D": D, "K": k_top, "K_tag": K_tag, "seed": seed, "split": split,
                "recon_mse": rec["recon_mse"],
                "mean_cos_z_zq": rec["mean_cos_z_zq"],
                "neighbor_overlap_10": n.get("overlap@10"),
                "neighbor_overlap_50": n.get("overlap@50"),
                "collision_rate": coll["collision_rate"],
                "pct_singletons_prefix2": pct_sng_k2,
                "pct_singletons_prefix3": pct_sng_k3,
            })
    return rows


def main() -> None:
    rows = (
        _rows_for_variant(MAIN_SAVED, _PAT_BASE, "base")
        + _rows_for_variant(RESEARCH_SAVED, _PAT_ZCA, "whitened_zca")
        + _rows_for_variant(RESEARCH_SAVED, _PAT_PCA, "whitened_pca")
    )
    if not rows:
        print("no analysis.json discovered — run eval scripts first")
        return
    df = pl.DataFrame(rows)
    RESEARCH_RESULTS.mkdir(parents=True, exist_ok=True)
    df.write_csv(RESEARCH_RESULTS / "base_vs_whitened.csv")
    print(f"wrote {RESEARCH_RESULTS / 'base_vs_whitened.csv'}")

    agg_cols = [
        "recon_mse", "mean_cos_z_zq",
        "neighbor_overlap_10", "neighbor_overlap_50",
        "collision_rate", "pct_singletons_prefix2", "pct_singletons_prefix3",
    ]
    aggs: list[pl.Expr] = []
    for c in agg_cols:
        aggs.append(pl.col(c).mean().alias(f"{c}_mean"))
        aggs.append(pl.col(c).std(ddof=1).alias(f"{c}_std"))
    aggs.append(pl.len().alias("n_seeds"))
    summary = (
        df.group_by(["variant", "D", "K", "K_tag", "split"])
        .agg(aggs)
        .sort(["split", "D", "K", "K_tag", "variant"])
    )
    summary.write_csv(RESEARCH_RESULTS / "base_vs_whitened_summary.csv")
    print(f"wrote {RESEARCH_RESULTS / 'base_vs_whitened_summary.csv'}")

    print("\n=== base vs whitened — mean ± std over seeds ===\n")
    key_cols = [
        ("recon_mse", 4),
        ("mean_cos_z_zq", 4),
        ("neighbor_overlap_10", 4),
        ("neighbor_overlap_50", 4),
        ("pct_singletons_prefix2", 4),
        ("collision_rate", 4),
    ]
    for split in ("val", "test"):
        print(f"--- split={split} ---")
        sub = summary.filter(pl.col("split") == split)
        header = f"{'variant':<16}  {'D':>2} {'K_tag':>16}  " + "  ".join(f"{c:>22}" for c, _ in key_cols)
        print(header)
        for r in sub.iter_rows(named=True):
            row_str = f"{r['variant']:<16}  {r['D']:>2} {r['K_tag']:>16}  "
            for c, prec in key_cols:
                m = r[f"{c}_mean"]
                s = r[f"{c}_std"]
                cell = f"{m:.{prec}f} ± {s:.{prec}f}" if m is not None else "n/a"
                row_str += f"{cell:>22}  "
            print(row_str)
        print()

    target = summary.filter((pl.col("D") == 4) & (pl.col("K_tag") == "256") & (pl.col("split") == "val"))
    base = target.filter(pl.col("variant") == "base")
    wh_zca = target.filter(pl.col("variant") == "whitened_zca")
    wh_pca = target.filter(pl.col("variant") == "whitened_pca")
    if base.height == 0:
        print("no base baseline D=4 K=256 val — verdict unavailable")
        return

    print("=== VERDICT (D=4 K=256, val) ===")
    b = base.row(0, named=True)
    for variant, dfv in (("whitened_zca", wh_zca), ("whitened_pca", wh_pca)):
        if dfv.height == 0:
            print(f"{variant}: no runs found")
            continue
        v = dfv.row(0, named=True)
        d_overlap10 = v["neighbor_overlap_10_mean"] - b["neighbor_overlap_10_mean"]
        d_overlap50 = v["neighbor_overlap_50_mean"] - b["neighbor_overlap_50_mean"]
        d_sng2 = v["pct_singletons_prefix2_mean"] - b["pct_singletons_prefix2_mean"]
        d_recon = v["recon_mse_mean"] - b["recon_mse_mean"]
        d_cos = v["mean_cos_z_zq_mean"] - b["mean_cos_z_zq_mean"]
        print(f"{variant}:")
        print(f"  Δ neighbor_overlap@10     = {d_overlap10:+.4f}   (цель: ≥ +0.005)")
        print(f"  Δ neighbor_overlap@50     = {d_overlap50:+.4f}   (цель: ≥ 0)")
        print(f"  Δ pct_singletons(k=2)     = {d_sng2:+.4f}   (цель: ≤ 0, меньше — лучше)")
        print(f"  Δ recon_mse               = {d_recon:+.4f}   (информативно)")
        print(f"  Δ mean_cos_z_zq           = {d_cos:+.4f}   (информативно)")
        passes = d_overlap10 >= 0.005 and d_overlap50 >= 0.0 and d_sng2 <= 0.0
        print(f"  → {'✅ PASS' if passes else '❌ NOT RECOMMENDED'} под baseline")


if __name__ == "__main__":
    main()
