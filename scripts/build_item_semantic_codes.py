"""Build item-side HSK-Means semantic IDs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_item_id_map  # noqa: E402
from src.semantic_ids.item_codes import (  # noqa: E402
    build_item_hsk_codes,
    default_run_name,
    load_item_audio_embeddings,
    save_item_hsk_codes,
)


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


ITEM_CODES_DIR = REPO_ROOT / "artifacts" / "item_codes"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--branching",
        type=int,
        nargs="+",
        default=[16, 8, 8],
        help="Per-level HSK branching factors. Default: 16 8 8 (canonical).",
    )
    p.add_argument(
        "--min-cluster-size",
        type=int,
        default=5,
        help="Merge clusters smaller than this. Default: 5.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-init", type=int, default=5)
    p.add_argument("--max-iter", type=int, default=100)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override output directory. Default: artifacts/item_codes/<run_name>/",
    )
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Override run-name (otherwise built from branching/min_cluster_size/seed).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    branching = tuple(args.branching)
    run_name = args.run_name or default_run_name(
        branching=branching,
        min_cluster_size=args.min_cluster_size,
        seed=args.seed,
    )
    out_dir = args.out_dir or (ITEM_CODES_DIR / run_name)
    logger.info("loading item embeddings + item_id_map")
    item_id_map = load_item_id_map()
    embeddings = load_item_audio_embeddings(item_id_map)
    logger.info(
        "fit HSK-Means: n_items=%d d=%d branching=%s min_cluster_size=%d seed=%d",
        embeddings.shape[0],
        embeddings.shape[1],
        list(branching),
        args.min_cluster_size,
        args.seed,
    )
    result = build_item_hsk_codes(
        embeddings=embeddings,
        branching=branching,
        min_cluster_size=args.min_cluster_size,
        seed=args.seed,
        n_init=args.n_init,
        max_iter=args.max_iter,
    )
    logger.info(
        "fit done: n_items=%d nodes_per_level=%s code_vocab_size=%d "
        "train_recon_mse=%.6f train_mean_cos=%.4f",
        result.n_items,
        result.fit_result.nodes_per_level,
        result.code_vocab_size,
        result.fit_result.train_recon_mse,
        result.fit_result.train_mean_cos,
    )
    save_item_hsk_codes(out_dir, result)
    logger.info("saved to %s", out_dir.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
