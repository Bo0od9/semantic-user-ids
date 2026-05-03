"""Build item-side graph-based hierarchical codes."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_item_id_map, resolve_split_parquet  # noqa: E402
from src.sasrec.dataset import load_user_sequences  # noqa: E402
from src.semantic_ids.graph_codes import (  # noqa: E402
    Node2VecConfig,
    RecursiveLouvainConfig,
    build_item_graph_codes_louvain,
    build_item_graph_codes_n2v,
    default_graph_run_name,
    save_item_graph_codes,
)
from src.utils.seed import set_seed  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


ITEM_CODES_DIR = REPO_ROOT / "artifacts" / "item_codes"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=["n2v", "louvain"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--branching", type=int, nargs="+", default=[16, 8, 8])
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--min-cluster-size", type=int, default=5)
    p.add_argument("--resolution", type=float, default=1.0)
    p.add_argument("--n2v-dim", type=int, default=128)
    p.add_argument("--n2v-walk-length", type=int, default=20)
    p.add_argument("--n2v-walks-per-node", type=int, default=2)
    p.add_argument("--n2v-window", type=int, default=5)
    p.add_argument("--n2v-epochs", type=int, default=1)
    p.add_argument("--n2v-negatives", type=int, default=5)
    p.add_argument("--n2v-batch-size", type=int, default=16384)
    p.add_argument("--n2v-lr", type=float, default=0.025)
    p.add_argument("--n2v-p-return", type=float, default=1.0)
    p.add_argument("--n2v-q-inout", type=float, default=1.0)
    p.add_argument("--n2v-device", type=str, default="auto")
    p.add_argument(
        "--split-set", type=str, default="full",
        choices=["full", "subsample_10pct", "subsample_1pct"],
    )
    p.add_argument(
        "--save-embeddings", action="store_true",
        help="Persist node embeddings (item_embeddings.npy) for downstream debug.",
    )
    p.add_argument("--out-run", type=str, default=None)
    return p.parse_args(argv)


def _load_data(split_set: str):
    item_id_map = load_item_id_map()
    train_parquet = resolve_split_parquet(split_set, "train")
    train_sequences = load_user_sequences([train_parquet], item_id_map)
    return item_id_map, train_sequences


def _build_n2v(args: argparse.Namespace) -> tuple[Path, dict]:
    item_id_map, train_seqs = _load_data(args.split_set)
    n_items = int(item_id_map.n_items)
    branching = tuple(int(k) for k in args.branching)
    out_run = args.out_run or default_graph_run_name(
        method="n2v", side="item", branching=branching,
        min_cluster_size=int(args.min_cluster_size), seed=int(args.seed),
    )
    out_dir = ITEM_CODES_DIR / out_run
    if out_dir.exists():
        logger.warning("output dir exists; will overwrite: %s", out_dir)

    cfg = Node2VecConfig(
        dim=int(args.n2v_dim),
        walk_length=int(args.n2v_walk_length),
        n_walks_per_node=int(args.n2v_walks_per_node),
        p_return=float(args.n2v_p_return),
        q_inout=float(args.n2v_q_inout),
        window=int(args.n2v_window),
        n_epochs=int(args.n2v_epochs),
        n_negatives=int(args.n2v_negatives),
        batch_size=int(args.n2v_batch_size),
        learning_rate=float(args.n2v_lr),
        seed=int(args.seed),
        device=str(args.n2v_device),
    )
    logger.info("Method A item-side (n2v + HSK) | run=%s n_items=%d", out_run, n_items)
    logger.info("Node2Vec config: %s", cfg.to_dict())

    art = build_item_graph_codes_n2v(
        train_seqs, n_items=n_items, branching=branching,
        min_cluster_size=int(args.min_cluster_size), n2v_cfg=cfg,
        seed=int(args.seed), save_embeddings=bool(args.save_embeddings),
    )
    save_item_graph_codes(out_dir, art)
    return out_dir, art.metadata


def _build_louvain(args: argparse.Namespace) -> tuple[Path, dict]:
    item_id_map, train_seqs = _load_data(args.split_set)
    n_items = int(item_id_map.n_items)
    out_run = args.out_run or default_graph_run_name(
        method="louvain", side="item", depth=int(args.depth), seed=int(args.seed),
    )
    out_dir = ITEM_CODES_DIR / out_run
    if out_dir.exists():
        logger.warning("output dir exists; will overwrite: %s", out_dir)

    cfg = RecursiveLouvainConfig(
        depth=int(args.depth),
        resolution=float(args.resolution),
        min_cluster_size=int(args.min_cluster_size),
        seed=int(args.seed),
    )
    logger.info("Method B item-side (recursive Louvain) | run=%s n_items=%d", out_run, n_items)
    logger.info("Louvain config: %s", cfg.to_dict())

    art = build_item_graph_codes_louvain(
        train_seqs, n_items=n_items, cfg=cfg, seed=int(args.seed),
    )
    save_item_graph_codes(out_dir, art)
    return out_dir, art.metadata


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(int(args.seed), cudnn_deterministic=True)
    t0 = time.time()
    if args.method == "n2v":
        out_dir, meta = _build_n2v(args)
    else:
        out_dir, meta = _build_louvain(args)
    elapsed = time.time() - t0
    logger.info(
        "DONE | method=%s seed=%d wallclock=%.1fs out=%s",
        args.method, args.seed, elapsed, out_dir.relative_to(REPO_ROOT),
    )
    logger.info("metadata: %s", {k: meta[k] for k in (
        "method", "D", "code_vocab_size", "leaf_vocab_size", "cold_start_items",
    ) if k in meta})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
