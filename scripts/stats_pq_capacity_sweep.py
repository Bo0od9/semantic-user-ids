"""Statistics for the PQ capacity sweep."""

from __future__ import annotations

import argparse
import logging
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


def _load(run_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    p = REPO_ROOT / "saved" / run_name / "per_user_at10.npz"
    if not p.exists():
        return None
    a = np.load(p)
    return a["user_ids"].astype(np.int64), a["ndcg"].astype(np.float64)


def _aligned(template_a: str, template_b: str) -> tuple[np.ndarray, np.ndarray, list[float]] | None:
    sa: list[dict[int, float]] = []
    sb: list[dict[int, float]] = []
    for seed in SEEDS:
        a = _load(template_a.format(seed=seed))
        b = _load(template_b.format(seed=seed))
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "stats_pq_capacity_sweep.csv")
    args = p.parse_args()

    M2_TPL_REAL = "catboost_compat_compat_pq_strong_M2_compat_real__substrate_pq_M2K{K}_seed{seed}"
    M2_TPL_HASH = "catboost_compat_compat_pq_strong_M2_compat_random_hash_user__substrate_pq_M2K{K}_seed{seed}"
    M3_TPL_REAL = "catboost_compat_compat_pq_strong_compat_real__substrate_pq_M3K{K}_seed{seed}"
    M3_TPL_HASH = "catboost_compat_compat_pq_strong_compat_random_hash_user__substrate_pq_M3K{K}_seed{seed}"

    contrasts = [
        ("PQ_M2K32_real_vs_random_hash",  M2_TPL_REAL.replace("{K}", "32"),  M2_TPL_HASH.replace("{K}", "32"),  0.003, 1500, 2, 32, 10),
        ("PQ_M2K64_real_vs_random_hash",  M2_TPL_REAL.replace("{K}", "64"),  M2_TPL_HASH.replace("{K}", "64"),  0.003, 1500, 2, 64, 12),
        ("PQ_M2K128_real_vs_random_hash", M2_TPL_REAL.replace("{K}", "128"), M2_TPL_HASH.replace("{K}", "128"), 0.003, 1500, 2, 128, 14),
        ("PQ_M3K16_real_vs_random_hash",  M3_TPL_REAL.replace("{K}", "16"),  M3_TPL_HASH.replace("{K}", "16"),  0.003, 1500, 3, 16, 12),
        ("PQ_M3K32_real_vs_random_hash",  M3_TPL_REAL.replace("{K}", "32"),  M3_TPL_HASH.replace("{K}", "32"),  0.003, 1500, 3, 32, 15),
        ("PQ_M3K64_real_vs_random_hash",  M3_TPL_REAL.replace("{K}", "64"),  M3_TPL_HASH.replace("{K}", "64"),  0.003, 1500, 3, 64, 18),
        ("PQ_M3K256_real_vs_random_hash", M3_TPL_REAL.replace("{K}", "256"), M3_TPL_HASH.replace("{K}", "256"), 0.003, 1500, 3, 256, 24),
    ]
    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    metadata: list[dict] = []
    for name, treat, base, dthresh, n_min, M, K, bits in contrasts:
        out = _aligned(treat, base)
        if out is None:
            logger.warning("skip %s: missing files", name)
            continue
        a_mean, b_mean, per_seed = out
        triples.append((name, a_mean, b_mean))
        sign_consistent = all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)
        metadata.append({
            "name": name,
            "M": M,
            "K": K,
            "nominal_bits": bits,
            "n_paired": int(len(a_mean)),
            "delta_threshold": dthresh,
            "n_min": n_min,
            "mean_delta": float((a_mean - b_mean).mean()),
            "sign_consistent_3_of_3": sign_consistent,
            "per_seed_delta_42": per_seed[0],
            "per_seed_delta_43": per_seed[1],
            "per_seed_delta_44": per_seed[2],
        })

    if not triples:
        logger.warning("no PQ paired triples available")
        return 0
    df = paired_family_report(triples, alpha=0.05, correction="holm", n_bootstrap=10000, seed=0, alternative="two-sided")
    family = pl.from_pandas(df)
    meta = pl.DataFrame(metadata)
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
    print(merged)
    print()
    print("Per-seed deltas:")
    for d in metadata:
        print(
            f"  {d['name']}: per_seed=[{d['per_seed_delta_42']:+.5f}, "
            f"{d['per_seed_delta_43']:+.5f}, {d['per_seed_delta_44']:+.5f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
