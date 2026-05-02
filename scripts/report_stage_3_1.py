"""Compact textual report for the fusion results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, pstdev, stdev

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.paths import SAVED_DIR  # noqa: E402


RUN_TEMPLATES = [
    ("SASRec-ID baseline",        "sasrec_id_seed{seed}"),
    ("Fusion-3.1 real",           "fusion_3_1_real_seed{seed}"),
    ("Fusion-3.1 permuted",       "fusion_3_1_permuted_seed{seed}"),
    ("Fusion-3.1 PCA k=12",       "fusion_3_1_pca_k12_seed{seed}"),
    ("Fusion-3.2 frozen z_q",     "fusion_3_2_seed{seed}"),
]


def _load(run_slug: str, seeds: list[int]) -> dict[str, list[float]] | None:
    per_seed: dict[str, list[float]] = {}
    for s in seeds:
        path = SAVED_DIR / run_slug.format(seed=s) / "metrics.json"
        if not path.exists():
            return None
        data = json.load(open(path, encoding="utf-8"))
        for split in ("val", "test"):
            for metric, per_k in data[split].items():
                for k, v in per_k.items():
                    col = f"{split}/{metric}@{k}"
                    per_seed.setdefault(col, []).append(float(v))
    return per_seed


def _agg(vals: list[float]) -> tuple[float, float]:
    m = mean(vals)
    s = stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    rows: list[dict] = []
    for display_name, slug in RUN_TEMPLATES:
        got = _load(slug, args.seeds)
        if got is None:
            print(f"[skip] {display_name}: missing runs")
            continue
        rows.append({"name": display_name, "slug": slug, **got})

    KEY = ["test/recall@10", "test/ndcg@10", "test/hitrate@10", "test/recall@100",
           "val/recall@10", "val/ndcg@10"]
    print("\n=== §3.1 / §3.2 results (mean ± std over {} seeds) ===\n".format(len(args.seeds)))
    header = "{:30s}  " + "  ".join(f"{k:>18s}" for k in KEY)
    print(header.format("model"))
    print("-" * (30 + 20 * len(KEY)))

    for r in rows:
        vals = []
        for col in KEY:
            m, s = _agg(r[col])
            vals.append(f"{m:.4f} ± {s:.4f}")
        print("{:30s}  ".format(r["name"][:30]) + "  ".join(f"{v:>18s}" for v in vals))

    if rows and rows[0]["name"] == "SASRec-ID baseline":
        base = rows[0]
        print("\n=== Δ vs SASRec-ID baseline (test/NDCG@10, test/Recall@10) ===\n")
        print("{:30s}  {:>15s}  {:>15s}".format("model", "Δ test/N@10", "Δ test/R@10"))
        for r in rows[1:]:
            d_ndcg = mean(r["test/ndcg@10"]) - mean(base["test/ndcg@10"])
            d_rec = mean(r["test/recall@10"]) - mean(base["test/recall@10"])
            rel_ndcg = 100 * d_ndcg / mean(base["test/ndcg@10"])
            rel_rec = 100 * d_rec / mean(base["test/recall@10"])
            print("{:30s}  {:+.4f} ({:+.2f}%)  {:+.4f} ({:+.2f}%)".format(
                r["name"][:30], d_ndcg, rel_ndcg, d_rec, rel_rec))


if __name__ == "__main__":
    main()
