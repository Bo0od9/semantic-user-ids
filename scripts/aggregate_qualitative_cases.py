"""Build qualitative HSK-Means hierarchy case studies."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.data import load_item_id_map, resolve_split_parquet  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_train_interactions(split_set: str = "full") -> pl.DataFrame:
    p = resolve_split_parquet(split_set, "train")
    return pl.scan_parquet(p).select("uid", "item_id").collect()


def _entropy(counts: np.ndarray) -> float:
    if counts.sum() == 0:
        return 0.0
    p = counts.astype(np.float64) / counts.sum()
    nz = p > 0
    return float(-(p[nz] * np.log(p[nz])).sum())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--substrate", type=str, default="content", choices=["content"])
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument(
        "--out-csv",
        type=Path,
        default=REPO_ROOT / "results" / "hierarchy_group_examples.csv",
    )
    args = p.parse_args(argv)

    seed = int(args.seed)
    user_codes_dir = (
        REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
        / f"hskmeans_B16-8-8_m5_seed{seed}"
    )
    item_codes_dir = (
        REPO_ROOT / "artifacts" / "item_codes"
        / f"hsk_content_B16-8-8_m5_seed{seed}"
    )
    user_codes = np.load(user_codes_dir / "train_codes.npy").astype(np.int64)
    user_uids = np.load(user_codes_dir / "train_user_ids.npy").astype(np.int64)
    item_codes = np.load(item_codes_dir / "item_codes.npy").astype(np.int64)
    logger.info(
        "loaded user codes %s, item codes %s, seed=%d",
        user_codes.shape, item_codes.shape, seed,
    )

    item_id_map = load_item_id_map()
    df = _load_train_interactions()
    raw_items = df["item_id"].to_numpy().astype(np.int64)
    keep = np.isin(raw_items, item_id_map.dense_to_raw)
    df = df.with_columns(pl.Series("keep", keep))
    df = df.filter(pl.col("keep")).drop("keep")
    raw_items = df["item_id"].to_numpy().astype(np.int64)
    dense_items = item_id_map.to_dense(raw_items)
    df = df.with_columns(pl.Series("dense_item", dense_items))
    uids = df["uid"].to_numpy().astype(np.int64)
    uid_to_row = {int(u): i for i, u in enumerate(user_uids)}
    user_row_per_interaction = np.array(
        [uid_to_row.get(int(u), -1) for u in uids], dtype=np.int64
    )
    keep2 = user_row_per_interaction >= 0
    user_row_per_interaction = user_row_per_interaction[keep2]
    dense_items = dense_items[keep2]

    item_distinct_users = np.zeros(item_codes.shape[0], dtype=np.int64)
    np.add.at(item_distinct_users, dense_items, 1)
    pop_q75 = np.quantile(item_distinct_users[item_distinct_users > 0], 0.75)
    pop_q25 = np.quantile(item_distinct_users[item_distinct_users > 0], 0.25)
    logger.info("item popularity quantiles: q25=%.0f, q75=%.0f", pop_q25, pop_q75)

    rows: list[dict] = []
    for depth in (1, 2, 3):
        keys = [tuple(int(c) for c in user_codes[i, :depth]) for i in range(user_codes.shape[0])]
        unique_keys = sorted(set(keys))
        key_to_g = {k: i for i, k in enumerate(unique_keys)}
        user_group = np.array([key_to_g[k] for k in keys], dtype=np.int64)
        n_groups = len(unique_keys)
        group_size = np.zeros(n_groups, dtype=np.int64)
        np.add.at(group_size, user_group, 1)
        interaction_group = user_group[user_row_per_interaction]
        per_group_counts: list[Counter] = [Counter() for _ in range(n_groups)]
        for g, item in zip(interaction_group, dense_items, strict=True):
            per_group_counts[g][int(item)] += 1
        for g in range(n_groups):
            cnt = per_group_counts[g]
            if not cnt:
                continue
            top_items = cnt.most_common(args.top_k)
            top_item_ids = [it for it, _ in top_items]
            top_item_share = top_items[0][1] / max(1, sum(cnt.values()))
            top_item_codes_array = item_codes[top_item_ids]
            leaf_clusters = top_item_codes_array[:, -1] if top_item_codes_array.size else np.array([])
            n_unique_leaf = int(np.unique(leaf_clusters).size) if leaf_clusters.size else 0
            top_pops = item_distinct_users[top_item_ids]
            head_share = float((top_pops >= pop_q75).mean())
            tail_share = float((top_pops <= pop_q25).mean())
            counts_arr = np.array([c for _, c in top_items], dtype=np.float64)
            entropy = _entropy(counts_arr)
            rows.append({
                "seed": seed,
                "depth": depth,
                "group_key": "_".join(str(c) for c in unique_keys[g]),
                "group_size_users": int(group_size[g]),
                "n_total_listens": int(sum(cnt.values())),
                "top1_item_share": float(top_item_share),
                "topk_n_unique_leaf_clusters": n_unique_leaf,
                "topk_head_share": head_share,
                "topk_tail_share": tail_share,
                "topk_entropy_nats": entropy,
                "top3_item_ids": ",".join(str(it) for it in top_item_ids[:3]),
            })
        logger.info(
            "depth=%d: %d groups, mean size=%.1f",
            depth, n_groups, group_size.mean(),
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out_csv)
    logger.info("wrote %s (%d rows)", out_csv, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
