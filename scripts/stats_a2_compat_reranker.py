"""Paired statistics for the corrected-candidate compatibility reranker."""

from __future__ import annotations

import argparse
import json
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


COMPARISONS: list[tuple[str, str, str]] = [
    ("D2_1_a2_compat_content_within_train_only",
     "catboost_compat_compat_strong_compat_real_seed{seed}",
     "catboost_compat_compat_strong_compat_real__substrate_content_hsk__a2_seed{seed}"),
    ("D2_2_a2_compat_louvain_within_train_only",
     "catboost_compat_compat_strong_compat_real__substrate_louvain_seed{seed}",
     "catboost_compat_compat_strong_compat_real__substrate_louvain__a2_seed{seed}"),
    ("D2_3_a2_compat_n2v_within_train_only",
     "catboost_compat_compat_strong_compat_real__substrate_n2v_seed{seed}",
     "catboost_compat_compat_strong_compat_real__substrate_n2v__a2_seed{seed}"),
    ("D2_4_a2_compat_flat_within_train_only",
     "catboost_compat_compat_flat_strong_compat_real__substrate_flat_K1024_seed{seed}",
     "catboost_compat_compat_flat_strong_compat_real__substrate_flat_K1024__a2_seed{seed}"),
]
SEEDS = (42, 43, 44)
WITHIN_THRESHOLD = 0.001


def _load_per_user_at10(run_name_template: str, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
    path = REPO_ROOT / "saved" / run_name_template.format(seed=seed) / "per_user_at10.npz"
    if not path.exists():
        return None
    arr = np.load(path)
    return arr["user_ids"].astype(np.int64), arr["ndcg"].astype(np.float64)


def _aligned_means(template_a: str, template_b: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Return (a_mean, b_mean, common_uids, per_seed_diffs) aligned by uid intersection."""
    per_seed_a: list[dict[int, float]] = []
    per_seed_b: list[dict[int, float]] = []
    for seed in SEEDS:
        a = _load_per_user_at10(template_a, seed)
        b = _load_per_user_at10(template_b, seed)
        if a is None or b is None:
            raise FileNotFoundError(f"missing per_user_at10 for seed {seed}: a_template={template_a} b_template={template_b}")
        per_seed_a.append({int(u): float(v) for u, v in zip(a[0].tolist(), a[1].tolist())})
        per_seed_b.append({int(u): float(v) for u, v in zip(b[0].tolist(), b[1].tolist())})
    common = set(per_seed_a[0].keys())
    for d in per_seed_a[1:] + per_seed_b:
        common &= set(d.keys())
    common_uids = np.array(sorted(common), dtype=np.int64)
    a_per_seed = np.stack([np.array([d[int(u)] for u in common_uids]) for d in per_seed_a])
    b_per_seed = np.stack([np.array([d[int(u)] for u in common_uids]) for d in per_seed_b])
    a_mean = a_per_seed.mean(axis=0)
    b_mean = b_per_seed.mean(axis=0)
    per_seed_diffs = [(a_per_seed[s] - b_per_seed[s]).mean() for s in range(len(SEEDS))]
    return a_mean, b_mean, common_uids, per_seed_diffs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "stats_a2_compat_reranker.csv")
    args = p.parse_args()

    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    metadata: list[dict] = []
    for name, baseline_pat, a2_pat in COMPARISONS:
        try:
            a2_mean, base_mean, uids, per_seed_diffs = _aligned_means(a2_pat, baseline_pat)
        except FileNotFoundError as e:
            logger.warning("skip %s: %s", name, e)
            continue
        triples.append((name, a2_mean, base_mean))
        sign_consistent = all(d >= 0 for d in per_seed_diffs) or all(d <= 0 for d in per_seed_diffs)
        metadata.append({
            "name": name,
            "n_paired": int(len(uids)),
            "mean_delta": float((a2_mean - base_mean).mean()),
            "per_seed_deltas": per_seed_diffs,
            "sign_consistent_3_of_3": bool(sign_consistent),
            "within_threshold": float(WITHIN_THRESHOLD),
            "within_pass": bool(abs(float((a2_mean - base_mean).mean())) <= WITHIN_THRESHOLD),
        })

    if not triples:
        logger.error("no comparisons to run")
        return 1
    df = paired_family_report(
        triples, alpha=0.05, correction="holm", n_bootstrap=10000, seed=0, alternative="two-sided"
    )
    meta_df = pl.DataFrame(metadata)
    family_df = pl.from_pandas(df)
    out_df = family_df.join(
        meta_df.select(["name", "sign_consistent_3_of_3", "within_threshold", "within_pass"]),
        on="name", how="left",
    )
    out_df = out_df.with_columns(
        pl.when(pl.col("within_pass") & pl.col("sign_consistent_3_of_3"))
        .then(pl.lit("PASS"))
        .otherwise(pl.lit("NEGATIVE"))
        .alias("decision")
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_csv(args.out)
    print(out_df)
    print()
    print("Per-seed deltas (sanity sign-consistency):")
    for row in metadata:
        print(f"  {row['name']}: per_seed=[{row['per_seed_deltas'][0]:+.5f}, {row['per_seed_deltas'][1]:+.5f}, {row['per_seed_deltas'][2]:+.5f}]")
    logger.info("wrote %s (%d rows)", args.out.relative_to(REPO_ROOT), out_df.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
