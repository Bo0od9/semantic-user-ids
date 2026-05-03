"""Build user-prefix × item-prefix compatibility tables."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import product
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.data import load_item_id_map  # noqa: E402
from src.data.paths import resolve_split_parquet  # noqa: E402
from src.retrieval.group_retrieval import build_user_item_matrix  # noqa: E402
from src.sasrec.dataset import load_user_sequences  # noqa: E402
from src.semantic_stats.compatibility import build_compatibility_table  # noqa: E402
from src.utils.manifest import record_run  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


USER_CODES_DIR = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
ITEM_CODES_DIR = REPO_ROOT / "artifacts" / "item_codes"
COMPAT_DIR = REPO_ROOT / "artifacts" / "compatibility"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for both user and item HSK runs. Default: 42.",
    )
    p.add_argument(
        "--user-run",
        type=str,
        default=None,
        help="Override user-codes run name (default: hskmeans_B16-8-8_m5_seed{seed}).",
    )
    p.add_argument(
        "--item-run",
        type=str,
        default=None,
        help="Override item-codes run name (default: hsk_content_B16-8-8_m5_seed{seed}).",
    )
    p.add_argument(
        "--out-run",
        type=str,
        default=None,
        help="Override output run name.",
    )
    p.add_argument(
        "--user-codes-dir",
        type=str,
        default=None,
        help=(
            "Override the directory containing user-codes runs. Default: "
            "research/hskmeans/artifacts/user_codes/. Use "
            "artifacts/user_codes/ for Sprint 7 flat / PQ / PCA codes."
        ),
    )
    p.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Depths to enumerate for both users and items. Default: 1 2 3.",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Smoothing strength toward marginal P(h). Default: 1.0.",
    )
    p.add_argument(
        "--split-set",
        type=str,
        default="full",
        choices=["full", "subsample_10pct", "subsample_1pct"],
    )
    p.add_argument(
        "--source-splits",
        type=str,
        nargs="+",
        default=["train"],
        choices=["train", "val"],
        help=(
            "Splits whose interactions feed compatibility counts. Default: "
            "'train' (Sprint 2/5/7 baseline). Use 'train val' for Block D "
            "A2-compatible compat tables — counts include val listens, "
            "matching SASRec test state (train ∪ val frozen at cutoff)."
        ),
    )
    p.add_argument(
        "--out-namespace",
        type=str,
        default="",
        help=(
            "Optional prefix prepended to the output run name (e.g. 'a2_'). "
            "Used by Block D to separate train-only and A2 namespaces."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    user_run = args.user_run or f"hskmeans_B16-8-8_m5_seed{args.seed}"
    item_run = args.item_run or f"hsk_content_B16-8-8_m5_seed{args.seed}"
    base_out_run = args.out_run or f"hsk_user_x_hsk_item_seed{args.seed}"
    out_run = f"{args.out_namespace}{base_out_run}" if args.out_namespace else base_out_run
    user_codes_root = (
        Path(args.user_codes_dir).resolve()
        if args.user_codes_dir
        else USER_CODES_DIR
    )
    user_dir = user_codes_root / user_run
    item_dir = ITEM_CODES_DIR / item_run
    out_dir = COMPAT_DIR / out_run
    out_dir.mkdir(parents=True, exist_ok=True)
    source_parquets = [
        resolve_split_parquet(args.split_set, split) for split in args.source_splits
    ]

    with record_run(
        experiment_id="compat_tables",
        seed=args.seed,
        config_path=str((out_dir / "metadata.json").relative_to(REPO_ROOT)),
        output_paths=[out_dir / "metadata.json"],
        input_artifacts=[user_dir, item_dir, *source_parquets],
        notes=(
            f"depths={args.depths},alpha={args.alpha},out_run={out_run},"
            f"source_splits={args.source_splits}"
        ),
    ) as run:
        return _build(args, user_dir, item_dir, out_dir, out_run, user_run, item_run, source_parquets, run)


def _build(args, user_dir, item_dir, out_dir, out_run, user_run, item_run, source_parquets, run) -> int:
    logger.info("loading user codes from %s", user_dir.relative_to(REPO_ROOT))
    user_codes_all = np.load(user_dir / "train_codes.npy")
    user_ids_all = np.load(user_dir / "train_user_ids.npy")
    with (user_dir / "extraction.json").open() as fh:
        user_meta = json.load(fh)
    logger.info("user codes: %s, %d train users", user_codes_all.shape, user_ids_all.shape[0])

    logger.info("loading item codes from %s", item_dir.relative_to(REPO_ROOT))
    item_codes = np.load(item_dir / "item_codes.npy")
    with (item_dir / "extraction.json").open() as fh:
        item_meta = json.load(fh)
    logger.info("item codes: %s, %d items", item_codes.shape, item_codes.shape[0])

    logger.info(
        "loading sequences (split_set=%s, source_splits=%s)",
        args.split_set,
        args.source_splits,
    )
    item_id_map = load_item_id_map()
    train_sequences = load_user_sequences(
        source_parquets,
        item_id_map,
    )
    logger.info(
        "sequences loaded: %d users, source_splits=%s",
        len(train_sequences),
        args.source_splits,
    )

    user_ids_set = set(int(u) for u in user_ids_all.tolist())
    seq_users = np.fromiter((int(u) for u in train_sequences.keys()), dtype=np.int64)
    common_users = np.array(sorted(set(seq_users.tolist()) & user_ids_set), dtype=np.int64)
    logger.info(
        "common users (codes ∩ train_seqs): %d (codes: %d, sequences: %d)",
        common_users.shape[0],
        user_ids_all.shape[0],
        len(train_sequences),
    )
    sub_sequences = {int(u): train_sequences[int(u)] for u in common_users.tolist()}
    M = build_user_item_matrix(sub_sequences, common_users, n_items=item_codes.shape[0])
    logger.info(
        "M shape: %s, total interactions: %d",
        M.shape,
        int(M.sum()),
    )

    uid_to_row = {int(u): i for i, u in enumerate(user_ids_all.tolist())}
    code_rows = np.asarray(
        [uid_to_row[int(u)] for u in common_users.tolist()],
        dtype=np.int64,
    )
    user_codes = user_codes_all[code_rows]
    assert user_codes.shape[0] == common_users.shape[0]

    metadata = {
        "out_run": out_run,
        "user_run": user_run,
        "item_run": item_run,
        "seed": int(args.seed),
        "split_set": args.split_set,
        "source_splits": list(args.source_splits),
        "alpha": float(args.alpha),
        "depths": [int(d) for d in args.depths],
        "n_train_users": int(common_users.shape[0]),
        "n_items": int(item_codes.shape[0]),
        "n_total_interactions": int(M.sum()),
        "user_meta": {
            "branching": user_meta.get("branching"),
            "nodes_per_level": user_meta.get("nodes_per_level"),
        },
        "item_meta": {
            "branching": item_meta.get("branching"),
            "nodes_per_level": item_meta.get("nodes_per_level"),
        },
        "tables": [],
    }

    Du = user_codes.shape[1]
    Di = item_codes.shape[1]
    for du, di in product(args.depths, args.depths):
        if du > Du or di > Di:
            logger.warning("skip (du=%d, di=%d) — exceeds code depth", du, di)
            continue
        logger.info("building compat table (du=%d, di=%d)", du, di)
        table = build_compatibility_table(
            user_codes=user_codes,
            item_codes=item_codes,
            M=M,
            du=du,
            di=di,
            alpha=float(args.alpha),
        )
        npz_path = out_dir / f"compat_u{du}_i{di}.npz"
        np.savez_compressed(npz_path, **table.to_npz_dict())
        run.add_output(npz_path)
        metadata["tables"].append(
            {
                "du": du,
                "di": di,
                "n_user_groups": int(table.user_group_keys.shape[0]),
                "n_item_groups": int(table.item_group_keys.shape[0]),
                "compat_min": float(table.compat.min()),
                "compat_max": float(table.compat.max()),
                "compat_mean": float(table.compat.mean()),
                "compat_p95_abs": float(np.quantile(np.abs(table.compat), 0.95)),
                "fraction_positive": float((table.compat > 0).mean()),
                "path": npz_path.relative_to(REPO_ROOT).as_posix(),
            }
        )
        logger.info(
            "  → %s : compat range [%.3f, %.3f], frac_positive=%.3f",
            npz_path.relative_to(REPO_ROOT),
            metadata["tables"][-1]["compat_min"],
            metadata["tables"][-1]["compat_max"],
            metadata["tables"][-1]["fraction_positive"],
        )

    with (out_dir / "metadata.json").open("w") as fh:
        json.dump(metadata, fh, indent=2)
    logger.info("metadata → %s", (out_dir / "metadata.json").relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
