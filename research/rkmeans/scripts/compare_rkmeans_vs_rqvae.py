"""Summary table: RQ-VAE vs RK-Means (plain and decorrelated)."""

from __future__ import annotations

import json
import logging
import re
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
RKMEANS_SAVED = RESEARCH_ROOT / "saved"
RESULTS = RESEARCH_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

_RQVAE_PAT = re.compile(r"^rqvae_D(\d+)_K(\d+)_seed(\d+)$")
_RKMEANS_PAT = re.compile(r"^(rkmeans_decorr|rkmeans)_D(\d+)_K(\d+)_seed(\d+)$")


def _collect_rows() -> tuple[list[dict], list[dict]]:
    """Per-row metrics plus prefixes."""
    main: list[dict] = []
    prefix: list[dict] = []
    sources = [
        ("rqvae", SAVED_DIR, _RQVAE_PAT),
        ("rkmeans", RKMEANS_SAVED, _RKMEANS_PAT),
    ]
    for label, base, pat in sources:
        for p in sorted(base.glob("rkmeans*_seed*" if label == "rkmeans" else "rqvae_*_seed*")):
            m = pat.match(p.name)
            if not m:
                continue
            apath = p / "analysis.json"
            if not apath.exists():
                continue
            a = json.loads(apath.read_text())
            if label == "rkmeans":
                tokenizer, D, K, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            else:
                tokenizer = "rqvae"
                D, K, seed = int(m.group(1)), int(m.group(2)), int(m.group(3))
            for split, body in a.get("splits", {}).items():
                rec = body.get("reconstruction", {})
                contrib = body.get("level_contributions", {})
                coll = body.get("collisions", {})
                neigh = body.get("neighbor_overlap", {})
                main.append({
                    "tokenizer": tokenizer,
                    "D": D, "K": K, "seed": seed, "split": split,
                    "mean_cos_z_zq": rec.get("mean_cos_z_zq"),
                    "median_cos_z_zq": rec.get("median_cos_z_zq"),
                    "mean_l2_z_zq": rec.get("mean_l2_z_zq"),
                    "recon_mse": rec.get("recon_mse"),
                    "energy_captured_ratio": contrib.get("energy_captured_ratio"),
                    "first_level_energy_drop": (contrib.get("relative_drop_per_level") or [None])[0],
                    "unique_ratio": coll.get("unique_ratio"),
                    "collision_rate": coll.get("collision_rate"),
                    "neighbor_overlap_10": neigh.get("overlap@10"),
                    "neighbor_overlap_50": neigh.get("overlap@50"),
                })
                for pr in body.get("prefix", []):
                    prefix.append({
                        "tokenizer": tokenizer,
                        "D": D, "K": K, "seed": seed, "split": split,
                        "k": pr["k"],
                        "n_groups": pr["n_groups"],
                        "pct_singletons": pr["pct_singletons"],
                        "pct_groups_ge_5": pr["pct_groups_ge_5"],
                    })
    return main, prefix


_AGG_COLS = (
    "mean_cos_z_zq", "recon_mse", "energy_captured_ratio",
    "first_level_energy_drop",
    "unique_ratio", "collision_rate",
    "neighbor_overlap_10", "neighbor_overlap_50",
)


def _summary(main: pl.DataFrame) -> pl.DataFrame:
    aggs = []
    for c in _AGG_COLS:
        if c not in main.columns:
            continue
        aggs.append(pl.col(c).mean().alias(f"{c}_mean"))
        aggs.append(pl.col(c).std(ddof=1).alias(f"{c}_std"))
    aggs.append(pl.len().alias("n_seeds"))
    return (
        main.group_by(["tokenizer", "D", "K", "split"])
        .agg(aggs)
        .sort(["split", "tokenizer", "D", "K"])
    )


def _stability_rows() -> list[dict]:
    out: list[dict] = []
    for p in sorted(SAVED_DIR.glob("seed_stability_*.json")):
        s = json.loads(p.read_text())
        D = int(s["D"])
        Kl = s["K_per_level"]
        K = Kl[0] if all(k == Kl[0] for k in Kl) else None
        if K is None:
            continue
        for split, body in s["splits"].items():
            out.append({
                "tokenizer": "rqvae",
                "D": D, "K": K, "split": split,
                "full_code_match_rate": body["full_code_match_rate"],
                "mean_cos_zq": body.get("mean_cos_zq"),
            })
    for p in sorted(RKMEANS_SAVED.glob("seed_stability_*.json")):
        s = json.loads(p.read_text())
        D = int(s["D"])
        Kl = s["K_per_level"]
        K = Kl[0] if all(k == Kl[0] for k in Kl) else None
        if K is None:
            continue
        tokenizer = str(s.get("tokenizer", p.stem.split("_")[2]))
        for split, body in s["splits"].items():
            out.append({
                "tokenizer": tokenizer,
                "D": D, "K": K, "split": split,
                "full_code_match_rate": body["full_code_match_rate"],
                "mean_cos_zq": body.get("mean_cos_zq"),
            })
    return out


def _markdown_summary(s: pl.DataFrame) -> str:
    """Human-readable summary."""
    lines: list[str] = []
    for split in ("val", "test"):
        sub = s.filter(pl.col("split") == split).sort(["D", "tokenizer", "K"])
        if sub.height == 0:
            continue
        lines.append(f"### Split: {split}")
        lines.append("")
        lines.append("| tokenizer | D | K | recon_mse | cos(z,z_q) | ov@10 | ov@50 | coll | drop_l0 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in sub.iter_rows(named=True):
            lines.append(
                f"| {r['tokenizer']} | {r['D']} | {r['K']} | "
                f"{r['recon_mse_mean']:.4f}±{r['recon_mse_std'] or 0:.4f} | "
                f"{r['mean_cos_z_zq_mean']:.4f} | "
                f"{r['neighbor_overlap_10_mean'] or 0:.4f} | "
                f"{r['neighbor_overlap_50_mean'] or 0:.4f} | "
                f"{r['collision_rate_mean']:.4f} | "
                f"{r['first_level_energy_drop_mean']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    main_rows, prefix_rows = _collect_rows()
    if not main_rows:
        logger.warning("нет analysis.json ни в saved/, ни в research/rkmeans/saved/")
        return

    main = pl.DataFrame(main_rows)
    main.write_csv(RESULTS / "rkmeans_vs_rqvae.csv")
    logger.info(f"{RESULTS / 'rkmeans_vs_rqvae.csv'}")

    summary = _summary(main)
    summary.write_csv(RESULTS / "rkmeans_vs_rqvae_summary.csv")
    logger.info(f"{RESULTS / 'rkmeans_vs_rqvae_summary.csv'}")

    if prefix_rows:
        pl.DataFrame(prefix_rows).write_csv(RESULTS / "rkmeans_vs_rqvae_prefix.csv")
        logger.info(f"{RESULTS / 'rkmeans_vs_rqvae_prefix.csv'}")

    stab_rows = _stability_rows()
    if stab_rows:
        pl.DataFrame(stab_rows).sort(["D", "tokenizer", "split"]).write_csv(RESULTS / "rkmeans_vs_rqvae_stability.csv")
        logger.info(f"{RESULTS / 'rkmeans_vs_rqvae_stability.csv'}")

    md = _markdown_summary(summary)
    (RESULTS / "rkmeans_vs_rqvae.md").write_text(md + "\n", encoding="utf-8")
    logger.info(f"{RESULTS / 'rkmeans_vs_rqvae.md'}")

    print()
    print("=== VAL summary ===")
    with pl.Config(tbl_rows=50, tbl_cols=20, float_precision=4):
        print(summary.filter(pl.col("split") == "val").select(
            "tokenizer", "D", "K",
            "recon_mse_mean", "mean_cos_z_zq_mean",
            "neighbor_overlap_10_mean", "neighbor_overlap_50_mean",
            "first_level_energy_drop_mean",
        ))

    if stab_rows:
        print()
        print("=== SEED STABILITY (val) ===")
        stab = pl.DataFrame(stab_rows).filter(pl.col("split") == "val").sort(["D", "tokenizer"])
        with pl.Config(tbl_rows=50, tbl_cols=20, float_precision=4):
            print(stab)


if __name__ == "__main__":
    main()
