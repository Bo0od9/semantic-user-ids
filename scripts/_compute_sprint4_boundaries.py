"""Compute frozen segment boundaries for the segment analysis."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO / "data" / "processed" / "train.parquet"
ITEM_CODES = REPO / "artifacts" / "item_codes" / "hsk_content_B16-8-8_m5_seed42"
OUT = REPO / "results" / "sprint4_segment_boundaries.json"


def main() -> None:
    train = pl.read_parquet(TRAIN)
    print(f"Train rows: {len(train):,} | unique users: {train['uid'].n_unique():,} | unique items: {train['item_id'].n_unique():,}")

    pop = (
        train.group_by("item_id").agg(pl.col("uid").n_unique().alias("distinct_pop"))
        .sort("item_id")
    )
    item_id_arr = pop["item_id"].to_numpy()
    distinct_pop = pop["distinct_pop"].to_numpy().astype(np.int64)
    pop_q25, pop_q75 = np.quantile(distinct_pop, [0.25, 0.75]).astype(int).tolist()
    print(f"Item popularity quartiles: q25={pop_q25}, q75={pop_q75}")
    is_tail = distinct_pop <= pop_q25
    is_head = distinct_pop > pop_q75
    print(f"  tail items: {int(is_tail.sum()):,} | head items: {int(is_head.sum()):,}")

    pop_map = dict(zip(item_id_arr.tolist(), distinct_pop.tolist(), strict=True))
    is_tail_map = dict(zip(item_id_arr.tolist(), is_tail.tolist(), strict=True))

    code_ids = np.load(ITEM_CODES / "item_ids.npy")
    codes = np.load(ITEM_CODES / "item_codes.npy")
    print(f"Item codes loaded: shape={codes.shape}, n_items={code_ids.shape[0]}")
    code_lvl1 = dict(zip(code_ids.tolist(), codes[:, 0].tolist(), strict=True))

    print("Computing per-user metrics...")
    user_stats: dict[int, dict] = {}
    grouped = train.group_by("uid").agg(pl.col("item_id"))

    for row in grouped.iter_rows():
        uid, items = row[0], row[1]
        n_listens = len(items)
        distinct_items = set(items)
        n_distinct = len(distinct_items)

        pops = [pop_map.get(it, 0) for it in items]
        mainstreamness = float(np.mean([math.log10(p + 1) for p in pops]))

        tail_frac = float(np.mean([1.0 if is_tail_map.get(it, False) else 0.0 for it in items]))

        repeatness = 1.0 - (n_distinct / n_listens) if n_listens > 0 else 0.0

        level1_counts: dict[int, int] = {}
        for it in distinct_items:
            c = code_lvl1.get(it)
            if c is None:
                continue
            level1_counts[c] = level1_counts.get(c, 0) + 1
        total = sum(level1_counts.values())
        if total == 0:
            taste_entropy = 0.0
        else:
            probs = np.array(list(level1_counts.values()), dtype=np.float64) / total
            taste_entropy = float(-(probs * np.log2(probs + 1e-12)).sum())

        user_stats[uid] = {
            "n_listens": n_listens,
            "n_distinct": n_distinct,
            "mainstreamness": mainstreamness,
            "tailness": tail_frac,
            "repeatness": repeatness,
            "taste_entropy": taste_entropy,
        }

    print(f"Computed for {len(user_stats):,} users.")

    metrics = ("mainstreamness", "tailness", "taste_entropy", "repeatness")
    boundaries = {}
    for m in metrics:
        vals = np.array([s[m] for s in user_stats.values()], dtype=np.float64)
        q25, q75 = np.quantile(vals, [0.25, 0.75]).tolist()
        boundaries[m] = {
            "q25": float(q25),
            "q75": float(q75),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "mean": float(vals.mean()),
            "std": float(vals.std()),
        }
        low_n = int((vals < q25).sum())
        mid_n = int(((vals >= q25) & (vals < q75)).sum())
        high_n = int((vals >= q75).sum())
        boundaries[m]["sizes"] = {"low": low_n, "mid": mid_n, "high": high_n}
        print(f"{m}: q25={q25:.4f}, q75={q75:.4f} | sizes low={low_n}, mid={mid_n}, high={high_n}")

    boundaries["item_popularity"] = {
        "q25": int(pop_q25),
        "q75": int(pop_q75),
        "n_tail_items": int(is_tail.sum()),
        "n_head_items": int(is_head.sum()),
        "n_torso_items": int(((distinct_pop > pop_q25) & (distinct_pop <= pop_q75)).sum()),
        "min": int(distinct_pop.min()),
        "max": int(distinct_pop.max()),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        json.dump(boundaries, f, indent=2)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
