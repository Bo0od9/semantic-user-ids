"""Paired statistics for the tuned weak BPRMF baselines."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.stats.paired import paired_family_report  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

SEEDS = (42, 43, 44)


def _load_per_user(run_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Load per-user (uid, ndcg@10) from weak per_user.parquet (split=test)"""
    base = REPO_ROOT / "saved" / run_name
    parq = base / "per_user.parquet"
    if parq.exists():
        df = pl.read_parquet(parq).filter(pl.col("split") == "test")
        if df.height == 0:
            return None
        return df["uid"].to_numpy().astype(np.int64), df["ndcg"].to_numpy().astype(np.float64)
    npz = base / "per_user_at10.npz"
    if not npz.exists():
        return None
    a = np.load(npz)
    return a["user_ids"].astype(np.int64), a["ndcg"].astype(np.float64)


def _aligned(template_a: str, template_b: str) -> tuple[np.ndarray, np.ndarray, list[float]] | None:
    sa: list[dict[int, float]] = []
    sb: list[dict[int, float]] = []
    for seed in SEEDS:
        a = _load_per_user(template_a.format(seed=seed))
        b = _load_per_user(template_b.format(seed=seed))
        if a is None or b is None:
            return None
        sa.append({int(u): float(v) for u, v in zip(a[0].tolist(), a[1].tolist())})
        sb.append({int(u): float(v) for u, v in zip(b[0].tolist(), b[1].tolist())})
    common = set(sa[0].keys())
    for d in sa[1:] + sb:
        common &= set(d.keys())
    uids = sorted(common)
    pa = np.stack([np.array([d[int(u)] for u in uids]) for d in sa])
    pb = np.stack([np.array([d[int(u)] for u in uids]) for d in sb])
    return pa.mean(axis=0), pb.mean(axis=0), [(pa[s] - pb[s]).mean() for s in range(len(SEEDS))]


def _pick_best_cell() -> tuple[int, str] | None:
    """Argmax mean val NDCG@10 over (d_model, lr_tag) cells."""
    rows = []
    for run_dir in sorted((REPO_ROOT / "saved").glob("d5_bprmf_none_d*_lr*_seed*")):
        m_path = run_dir / "metrics.json"
        if not m_path.exists():
            continue
        with m_path.open() as fh:
            m = json.load(fh)
        match = re.match(r"d5_bprmf_none_d(\d+)_lr(\w+)_seed(\d+)", run_dir.name)
        if not match:
            continue
        d_model = int(match.group(1))
        lr_tag = match.group(2)
        seed = int(match.group(3))
        ndcg_val = None
        if "val" in m:
            ndcg_val = (m["val"].get("ndcg") or {}).get("10") or (m["val"].get("ndcg") or {}).get(10)
        if ndcg_val is None:
            ndcg_val = (
                m.get("best_val_ndcg_at_10")
                or (m.get("metrics_val") or {}).get("ndcg", {}).get("10")
                or m.get("best_val")
            )
        if ndcg_val is None:
            continue
        rows.append({"d_model": d_model, "lr_tag": lr_tag, "seed": seed, "val_ndcg10": float(ndcg_val)})
    if not rows:
        return None
    df = pl.DataFrame(rows)
    summary = df.group_by(["d_model", "lr_tag"]).agg(pl.col("val_ndcg10").mean().alias("val_mean")).sort("val_mean", descending=True)
    if summary.height == 0:
        return None
    best = summary.row(0, named=True)
    return int(best["d_model"]), str(best["lr_tag"])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "stats_weak_tuned_baselines.csv")
    args = p.parse_args()

    best = _pick_best_cell()
    if best is None:
        logger.warning("D5 sweep not yet complete; cannot pick best cell")
        return 0
    best_d, best_lr_tag = best
    logger.info("D5 selection: d_model=%d, lr_tag=%s", best_d, best_lr_tag)

    tuned_no_code_pat = f"d5_bprmf_none_d{best_d}_lr{best_lr_tag}_seed{{seed}}"
    default_no_code_pat = "weak_bprmf_none_none_seed{seed}"
    semantic_codes_pat = "weak_bprmf_prefix_tokens_real_seed{seed}"

    contrasts = [
        ("D5_1_tuned_no_code_vs_default_no_code",
         tuned_no_code_pat, default_no_code_pat, 0.003, 5000),
        ("D5_2_semantic_codes_vs_tuned_no_code",
         semantic_codes_pat, tuned_no_code_pat, 0.003, 5000),
    ]
    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    metadata: list[dict] = []
    for name, treat, base, dthresh, n_min in contrasts:
        out = _aligned(treat, base)
        if out is None:
            logger.warning("skip %s: missing files", name)
            continue
        a_mean, b_mean, per_seed = out
        triples.append((name, a_mean, b_mean))
        sign_consistent = all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)
        metadata.append({
            "name": name,
            "n_paired": int(len(a_mean)),
            "delta_threshold": dthresh,
            "n_min": n_min,
            "mean_delta": float((a_mean - b_mean).mean()),
            "sign_consistent_3_of_3": sign_consistent,
            "per_seed_deltas": per_seed,
        })

    if not triples:
        logger.warning("no D5 contrasts available")
        return 0
    df = paired_family_report(triples, alpha=0.05, correction="holm", n_bootstrap=10000, seed=0, alternative="two-sided")
    family = pl.from_pandas(df)
    meta = pl.DataFrame([{k: v for k, v in d.items() if k != "per_seed_deltas"} for d in metadata])
    merged = family.join(meta, on="name", how="left")
    merged = merged.with_columns(
        pl.when(
            (pl.col("mean_delta") >= pl.col("delta_threshold"))
            & (pl.col("p_adj") < 0.05)
            & (pl.col("sign_consistent_3_of_3"))
            & (pl.col("n_paired") >= pl.col("n_min"))
        ).then(pl.lit("PASS")).otherwise(pl.lit("NEGATIVE")).alias("decision")
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.write_csv(args.out)
    print(f"\nBest tuned cell: d_model={best_d}, lr_tag={best_lr_tag}")
    print(merged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
