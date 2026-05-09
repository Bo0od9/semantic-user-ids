"""Integrated paired statistics over the diagnostic primary family."""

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
CUMULATIVE_FAMILY_SIZE = 51


def _load(run_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Load (uid, ndcg@10) from per_user_at10.npz (catboost) or"""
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


def _pick_d5_best_cell() -> tuple[int, str] | None:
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
        rows.append({"d_model": int(match.group(1)), "lr_tag": match.group(2), "seed": int(match.group(3)), "val_ndcg10": float(ndcg_val)})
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
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "stats_block_d.csv")
    args = p.parse_args()

    contrasts: list[tuple[str, str, str, float, int, str]] = [
        ("D1_1_sasrec_compat_real_vs_stats_only",
         "sasrec_compat_reranker__variant_sasrec_compat_real__M1000_seed{seed}",
         "sasrec_compat_reranker__variant_stats_only__M1000_seed{seed}",
         0.005, 1500, "greater"),
        ("D1_2_sasrec_compat_real_vs_sasrec_only_catboost",
         "sasrec_compat_reranker__variant_sasrec_compat_real__M1000_seed{seed}",
         "sasrec_compat_reranker__variant_sasrec_score_only_catboost__M1000_seed{seed}",
         0.005, 1500, "greater"),
        ("D1_3_sasrec_compat_real_vs_compat_permuted_user",
         "sasrec_compat_reranker__variant_sasrec_compat_real__M1000_seed{seed}",
         "sasrec_compat_reranker__variant_sasrec_compat_permuted_user__M1000_seed{seed}",
         0.005, 1500, "greater"),
        ("D1_4_sasrec_compat_real_vs_random_hash_item",
         "sasrec_compat_reranker__variant_sasrec_compat_real__M1000_seed{seed}",
         "sasrec_compat_reranker__variant_sasrec_compat_random_hash_item__M1000_seed{seed}",
         0.003, 1500, "greater"),
        ("D2_1_a2_compat_content_within_train_only",
         "catboost_compat_compat_strong_compat_real__substrate_content_hsk__a2_seed{seed}",
         "catboost_compat_compat_strong_compat_real_seed{seed}",
         0.001, 1500, "within"),
        ("D2_2_a2_compat_louvain_within_train_only",
         "catboost_compat_compat_strong_compat_real__substrate_louvain__a2_seed{seed}",
         "catboost_compat_compat_strong_compat_real__substrate_louvain_seed{seed}",
         0.001, 1500, "within"),
        ("D2_3_a2_compat_n2v_within_train_only",
         "catboost_compat_compat_strong_compat_real__substrate_n2v__a2_seed{seed}",
         "catboost_compat_compat_strong_compat_real__substrate_n2v_seed{seed}",
         0.001, 1500, "within"),
        ("D2_4_a2_compat_flat_within_train_only",
         "catboost_compat_compat_flat_strong_compat_real__substrate_flat_K1024__a2_seed{seed}",
         "catboost_compat_compat_flat_strong_compat_real__substrate_flat_K1024_seed{seed}",
         0.001, 1500, "within"),
        ("D3_1_louvain_vs_content_hsk_matched_large",
         "catboost_compat_compat_strong_compat_real__substrate_louvain_seed{seed}",
         "catboost_compat_compat_strong_compat_real__substrate_content_hsk_B32168_m3__matched_seed{seed}",
         0.005, 1500, "greater"),
        ("D3_2_louvain_vs_content_hsk_matched_small",
         "catboost_compat_compat_strong_compat_real__substrate_louvain_res0p75__matched_seed{seed}",
         "catboost_compat_compat_strong_compat_real_seed{seed}",
         0.005, 1500, "greater"),
    ]

    d5_best = _pick_d5_best_cell()
    if d5_best is not None:
        best_d, best_lr = d5_best
        contrasts.append((
            "D5_2_semantic_codes_bprmf_vs_tuned_no_code",
            "weak_bprmf_prefix_tokens_real_seed{seed}",
            f"d5_bprmf_none_d{best_d}_lr{best_lr}_seed{{seed}}",
            0.003, 5000, "greater",
        ))

    triples: list[tuple[str, np.ndarray, np.ndarray]] = []
    metadata: list[dict] = []
    for name, treat, base, dthresh, n_min, direction in contrasts:
        out = _aligned(treat, base)
        if out is None:
            logger.warning("skip %s: missing files (treat=%s base=%s)", name, treat.split('_seed')[0], base.split('_seed')[0])
            continue
        a_mean, b_mean, per_seed = out
        triples.append((name, a_mean, b_mean))
        sign_consistent = all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)
        within_pass = abs(float((a_mean - b_mean).mean())) <= dthresh if direction == "within" else None
        metadata.append({
            "name": name,
            "n_paired": int(len(a_mean)),
            "delta_threshold": dthresh,
            "n_min": n_min,
            "direction": direction,
            "mean_delta": float((a_mean - b_mean).mean()),
            "sign_consistent_3_of_3": bool(sign_consistent),
            "within_pass": bool(within_pass) if within_pass is not None else None,
            "per_seed_d_42": per_seed[0],
            "per_seed_d_43": per_seed[1],
            "per_seed_d_44": per_seed[2],
        })

    if not triples:
        logger.error("no contrasts available")
        return 1
    family = paired_family_report(triples, alpha=0.05, correction="holm", n_bootstrap=10000, seed=0, alternative="two-sided")
    family_pl = pl.from_pandas(family)
    meta_pl = pl.DataFrame(metadata)
    merged = family_pl.join(meta_pl, on="name", how="left")

    raw_p = merged.get_column("p_raw").to_list()
    n_block_d = len(raw_p)
    n_pad = max(0, CUMULATIVE_FAMILY_SIZE - n_block_d)
    padded_raw = list(raw_p) + [1.0] * n_pad
    from src.stats.multitest import holm_pvalues
    padded_adj = holm_pvalues(padded_raw)
    cumulative_adj = padded_adj[: n_block_d]
    merged = merged.with_columns(pl.Series("p_adj_holm_prereg51", cumulative_adj))

    def _decide(direction: str, mean_delta: float, p_adj_local: float, sign_ok: bool, n_paired: int, n_min: int, dthresh: float, within_pass: bool | None) -> str:
        if n_paired < n_min:
            return "INCONCLUSIVE"
        if direction == "within":
            return "PASS" if (within_pass and sign_ok) else "NEGATIVE"
        elif direction == "greater":
            if mean_delta < dthresh:
                return "NEGATIVE"
            if p_adj_local >= 0.05:
                return "NEGATIVE"
            if not sign_ok:
                return "NEGATIVE"
            return "PASS"
        return "?"

    decisions = [
        _decide(
            row["direction"], row["mean_delta"], row["p_adj"], row["sign_consistent_3_of_3"],
            row["n_paired"], row["n_min"], row["delta_threshold"], row["within_pass"],
        )
        for row in merged.iter_rows(named=True)
    ]
    merged = merged.with_columns(pl.Series("decision", decisions))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.write_csv(args.out)
    print(merged.select(["name", "n_paired", "mean_delta", "p_adj", "p_adj_holm_prereg51", "decision"]))
    print()
    print("Per-seed deltas:")
    for d in metadata:
        print(f"  {d['name']}: per_seed=[{d['per_seed_d_42']:+.5f}, {d['per_seed_d_43']:+.5f}, {d['per_seed_d_44']:+.5f}]")
    logger.info("wrote %s (%d rows)", args.out.relative_to(REPO_ROOT), merged.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
