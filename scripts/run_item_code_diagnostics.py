"""Item-code diagnostics for HSK semantic IDs."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.data import load_item_id_map  # noqa: E402
from src.data.paths import ITEM_EMBEDDINGS_PARQUET  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ITEM_CODES_DIR = REPO_ROOT / "artifacts" / "item_codes"
RESULTS_DIR = REPO_ROOT / "results"


def load_item_popularity(item_id_map) -> np.ndarray:
    """Return dense-indexed popularity vector ``(n_items,)`` int64."""
    df = pl.scan_parquet(ITEM_EMBEDDINGS_PARQUET).select("item_id", "popularity").collect()
    raw = df["item_id"].to_numpy().astype(np.int64)
    pop = df["popularity"].to_numpy().astype(np.int64)
    raw_in_map = np.isin(raw, item_id_map.dense_to_raw)
    raw = raw[raw_in_map]
    pop = pop[raw_in_map]
    dense = item_id_map.to_dense(raw)
    out = np.zeros(int(item_id_map.n_items), dtype=np.int64)
    out[dense] = pop
    return out


def gini(x: np.ndarray) -> float:
    """Gini coefficient of a non-negative vector."""
    arr = np.sort(np.asarray(x, dtype=np.float64))
    n = arr.shape[0]
    if n == 0 or arr.sum() == 0:
        return 0.0
    cumsum = np.cumsum(arr)
    return float((n + 1 - 2 * cumsum.sum() / arr.sum()) / n)


def entropy_bits(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def diagnose_run(
    run_dir: Path,
    popularity: np.ndarray,
    *,
    head_share_threshold: float = 0.75,
    tail_share_threshold: float = 0.25,
) -> tuple[list[dict[str, float | int | str]], dict[str, float]]:
    """Compute per-level diagnostics for a single run."""
    with (run_dir / "extraction.json").open() as fh:
        meta = json.load(fh)
    codes = np.load(run_dir / "item_codes.npy")
    n_items, D = int(codes.shape[0]), int(codes.shape[1])
    assert popularity.shape == (n_items,), (
        f"popularity shape {popularity.shape} != (n_items={n_items},)"
    )
    q25 = float(np.quantile(popularity, tail_share_threshold))
    q75 = float(np.quantile(popularity, head_share_threshold))
    is_tail = popularity <= q25
    is_head = popularity >= q75
    rows: list[dict[str, float | int | str]] = []
    for d in range(1, D + 1):
        prefix = codes[:, :d]
        keys, inverse = np.unique(prefix, axis=0, return_inverse=True)
        n_groups = int(keys.shape[0])
        group_sizes = np.bincount(inverse, minlength=n_groups).astype(np.int64)
        probs = group_sizes.astype(np.float64) / float(n_items)
        group_tail = np.bincount(inverse, weights=is_tail.astype(np.float64), minlength=n_groups)
        group_head = np.bincount(inverse, weights=is_head.astype(np.float64), minlength=n_groups)
        with np.errstate(divide="ignore", invalid="ignore"):
            tail_share = np.where(group_sizes > 0, group_tail / group_sizes, 0.0)
            head_share = np.where(group_sizes > 0, group_head / group_sizes, 0.0)
        group_pop_sum = np.bincount(
            inverse, weights=popularity.astype(np.float64), minlength=n_groups
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_pop_per_group = np.where(
                group_sizes > 0, group_pop_sum / group_sizes, 0.0
            )
        rows.append(
            {
                "run_name": run_dir.name,
                "seed": int(meta["seed"]),
                "branching": meta["branching_tag"],
                "level": d,
                "n_groups": n_groups,
                "mean_group_size": float(group_sizes.mean()),
                "median_group_size": float(np.median(group_sizes)),
                "min_group_size": int(group_sizes.min()),
                "max_group_size": int(group_sizes.max()),
                "pct_singletons": float((group_sizes == 1).mean()),
                "pct_groups_ge_5": float((group_sizes >= 5).mean()),
                "prefix_entropy_bits": entropy_bits(probs),
                "max_entropy_bits": float(np.log2(max(n_groups, 1))),
                "size_gini": gini(group_sizes),
                "tail_share_mean": float(tail_share.mean()),
                "tail_share_std": float(tail_share.std()),
                "head_share_mean": float(head_share.mean()),
                "head_share_std": float(head_share.std()),
                "mean_pop_per_group_avg": float(mean_pop_per_group.mean()),
                "mean_pop_per_group_std": float(mean_pop_per_group.std()),
            }
        )
    edges = {
        "q25_popularity": q25,
        "q75_popularity": q75,
        "n_tail_items": int(is_tail.sum()),
        "n_head_items": int(is_head.sum()),
        "n_items": n_items,
    }
    return rows, edges


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--codes-dir",
        type=Path,
        default=ITEM_CODES_DIR,
        help="Directory containing per-run item-codes subfolders.",
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=RESULTS_DIR / "item_code_diagnostics.csv",
    )
    p.add_argument(
        "--out-edges",
        type=Path,
        default=RESULTS_DIR / "item_pop_edges.json",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    item_id_map = load_item_id_map()
    popularity = load_item_popularity(item_id_map)
    runs = sorted(p for p in args.codes_dir.iterdir() if p.is_dir())
    if not runs:
        logger.error("no runs found under %s", args.codes_dir)
        return 1
    all_rows: list[dict[str, float | int | str]] = []
    edges_per_run: dict[str, dict[str, float]] = {}
    for run_dir in runs:
        if not (run_dir / "item_codes.npy").exists():
            logger.warning("skip %s — no item_codes.npy", run_dir.name)
            continue
        logger.info("diagnosing %s", run_dir.name)
        rows, edges = diagnose_run(run_dir, popularity)
        all_rows.extend(rows)
        edges_per_run[run_dir.name] = edges
    if not all_rows:
        logger.error("no diagnostics produced")
        return 1
    fieldnames = list(all_rows[0].keys())
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    with args.out_edges.open("w") as fh:
        json.dump(edges_per_run, fh, indent=2)
    logger.info(
        "wrote %d rows → %s",
        len(all_rows),
        args.out_csv.relative_to(REPO_ROOT),
    )
    logger.info("popularity edges → %s", args.out_edges.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
