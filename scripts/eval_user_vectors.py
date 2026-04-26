"""Evaluate pre-extracted user vectors against val/test targets."""

from __future__ import annotations

import argparse
import gc
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from src.data import build_targets, load_item_id_map  # noqa: E402
from src.metrics import (  # noqa: E402
    Embeddings,
    calc_metrics,
    per_user_primary,
    rank_items,
)
from src.utils.io import save_metrics  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


METRIC_NAMES_DEFAULT = [
    f"{m}@{k}"
    for m in ("recall", "ndcg", "hitrate", "coverage")
    for k in (10, 100)
]


def evaluate_split(
    vectors_dir: Path,
    split_set: str,
    split: str,
    metric_names: list[str],
    primary_k: int,
) -> tuple[dict[str, dict[int, float]], list[dict[str, float | int | str]]]:
    item_map = load_item_id_map()

    z = np.load(vectors_dir / f"{split}_vecs.npy")
    uids = np.load(vectors_dir / f"{split}_user_ids.npy").astype(np.int64)
    item_matrix = np.load(vectors_dir / "item_matrix.npy")

    assert z.shape[1] == item_matrix.shape[1], (
        f"shape mismatch: z {z.shape}, item_matrix {item_matrix.shape}"
    )
    assert item_matrix.shape[0] == item_map.n_items, (
        f"item_matrix rows ({item_matrix.shape[0]}) != n_items ({item_map.n_items})"
    )

    users_emb = Embeddings(
        ids=torch.from_numpy(uids).to(dtype=torch.long),
        embeddings=torch.from_numpy(z).to(dtype=torch.float32),
    )
    items_emb = Embeddings(
        ids=torch.arange(item_map.n_items, dtype=torch.long),
        embeddings=torch.from_numpy(item_matrix).to(dtype=torch.float32),
    )

    targets = build_targets(split_set, split, item_map, device="cpu")

    max_k = max(int(m.split("@")[1]) for m in metric_names)
    ranked = rank_items(users_emb, items_emb, num_items=max_k, show_progress=False)
    metrics = calc_metrics(ranked, targets, metric_names, show_progress=False)
    pu = per_user_primary(ranked, targets, k=primary_k, show_progress=False)

    rows: list[dict[str, float | int | str]] = []
    for uid, r, n in zip(
        pu["user_ids"].numpy().astype(np.int64).tolist(),
        pu["recall"].numpy().astype(np.float32).tolist(),
        pu["ndcg"].numpy().astype(np.float32).tolist(),
        strict=True,
    ):
        rows.append({"split": split, "uid": int(uid), "recall": float(r), "ndcg": float(n)})

    del ranked, users_emb, items_emb, targets
    gc.collect()
    return metrics, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors-dir", type=Path, required=True)
    parser.add_argument("--split-set", type=str, default="full")
    parser.add_argument("--primary-k", type=int, default=10)
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output dir for metrics.json / per_user.parquet (default: vectors-dir).",
    )
    args = parser.parse_args()

    out_dir = args.out or args.vectors_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, dict[int, float]]] = {}
    per_user_rows: list[dict[str, float | int | str]] = []
    for split in ("val", "test"):
        logger.info(f"evaluating split={split} from {args.vectors_dir}")
        metrics, rows = evaluate_split(
            vectors_dir=args.vectors_dir,
            split_set=args.split_set,
            split=split,
            metric_names=METRIC_NAMES_DEFAULT,
            primary_k=args.primary_k,
        )
        results[split] = metrics
        per_user_rows.extend(rows)

    save_metrics(out_dir / "metrics.json", results)
    pl.DataFrame(per_user_rows).write_parquet(out_dir / "per_user.parquet")
    logger.info(f"DONE. metrics → {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
