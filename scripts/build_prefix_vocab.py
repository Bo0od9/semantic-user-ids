"""Build hierarchical prefix-token vocabularies."""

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

from src.semantic_ids.prefix_tokens import (  # noqa: E402
    aggregate_oov_rates,
    build_prefix_vocab,
    encode_prefix,
    save_vocab,
    sha256_of_vocab,
)
from src.utils.manifest import record_run  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


USER_CODES_DIR = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
ITEM_CODES_DIR = REPO_ROOT / "artifacts" / "item_codes"
PREFIX_VOCAB_ROOT = REPO_ROOT / "artifacts" / "prefix_vocab"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for both user and item HSK runs.",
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
        "--out-dir",
        type=Path,
        default=None,
        help="Override output directory (default: artifacts/prefix_vocab/seed{seed}/).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed = int(args.seed)
    user_run = args.user_run or f"hskmeans_B16-8-8_m5_seed{seed}"
    item_run = args.item_run or f"hsk_content_B16-8-8_m5_seed{seed}"
    out_dir: Path = args.out_dir or (PREFIX_VOCAB_ROOT / f"seed{seed}")
    user_dir = USER_CODES_DIR / user_run
    item_dir = ITEM_CODES_DIR / item_run
    out_dir.mkdir(parents=True, exist_ok=True)

    user_train_path = user_dir / "train_codes.npy"
    user_val_path = user_dir / "val_codes.npy"
    user_test_path = user_dir / "test_codes.npy"
    item_codes_path = item_dir / "item_codes.npy"
    for p in (user_train_path, user_val_path, user_test_path, item_codes_path):
        if not p.exists():
            raise FileNotFoundError(f"required artefact missing: {p}")

    with record_run(
        experiment_id="prefix_vocab",
        seed=seed,
        config_path=str((out_dir / "user_vocab.json").relative_to(REPO_ROOT)),
        output_paths=[out_dir / "user_vocab.json", out_dir / "item_vocab.json"],
        input_artifacts=[user_dir, item_dir],
        notes=f"user_run={user_run},item_run={item_run}",
    ) as run:
        return _build(
            seed=seed,
            user_run=user_run,
            item_run=item_run,
            user_train_path=user_train_path,
            user_val_path=user_val_path,
            user_test_path=user_test_path,
            item_codes_path=item_codes_path,
            out_dir=out_dir,
            run=run,
        )


def _build(
    *,
    seed: int,
    user_run: str,
    item_run: str,
    user_train_path: Path,
    user_val_path: Path,
    user_test_path: Path,
    item_codes_path: Path,
    out_dir: Path,
    run,
) -> int:
    user_train_codes = np.load(user_train_path)
    user_val_codes = np.load(user_val_path)
    user_test_codes = np.load(user_test_path)
    item_codes = np.load(item_codes_path)
    logger.info(
        "user codes: train=%s val=%s test=%s item=%s",
        user_train_codes.shape,
        user_val_codes.shape,
        user_test_codes.shape,
        item_codes.shape,
    )
    if user_train_codes.shape[1] != item_codes.shape[1]:
        raise ValueError(
            "user/item codes must have matching depth; "
            f"got user.D={user_train_codes.shape[1]}, item.D={item_codes.shape[1]}"
        )

    user_vocab = build_prefix_vocab(
        user_train_codes, source=f"{user_run} train_codes"
    )
    item_vocab = build_prefix_vocab(
        item_codes, source=f"{item_run} item_codes"
    )
    logger.info(
        "user vocab sizes per level: %s",
        user_vocab.sizes,
    )
    logger.info(
        "item vocab sizes per level: %s",
        item_vocab.sizes,
    )

    for vocab, name in ((user_vocab, "user"), (item_vocab, "item")):
        sizes = vocab.sizes
        for l in range(len(sizes) - 1):
            if sizes[l] > sizes[l + 1]:
                raise AssertionError(
                    f"{name} vocab not monotonic across levels: sizes={sizes}"
                )
        for l, s in enumerate(sizes):
            if s <= 1:
                raise AssertionError(
                    f"{name} vocab level {l + 1} collapsed: size={s} (≤ 1)"
                )

    user_vocab_path = out_dir / "user_vocab.json"
    item_vocab_path = out_dir / "item_vocab.json"
    save_vocab(user_vocab, user_vocab_path)
    save_vocab(item_vocab, item_vocab_path)
    logger.info("saved %s", user_vocab_path.relative_to(REPO_ROOT))
    logger.info("saved %s", item_vocab_path.relative_to(REPO_ROOT))

    _, oov_train = encode_prefix(user_train_codes, user_vocab)
    _, oov_val = encode_prefix(user_val_codes, user_vocab)
    _, oov_test = encode_prefix(user_test_codes, user_vocab)
    train_rates = aggregate_oov_rates(oov_train, depth=user_vocab.depth)
    val_rates = aggregate_oov_rates(oov_val, depth=user_vocab.depth)
    test_rates = aggregate_oov_rates(oov_test, depth=user_vocab.depth)
    for k, v in train_rates.items():
        if v != 0.0:
            raise AssertionError(
                f"train OOV rate must be 0.0 (vocab built on train), got {k}={v}"
            )

    _, oov_items = encode_prefix(item_codes, item_vocab)
    item_rates = aggregate_oov_rates(oov_items, depth=item_vocab.depth)
    for k, v in item_rates.items():
        if v != 0.0:
            raise AssertionError(
                f"item OOV must be 0.0 (vocab built on item codes), got {k}={v}"
            )

    oov_payload = {
        "seed": seed,
        "user_run": user_run,
        "item_run": item_run,
        "user_vocab_sizes": list(user_vocab.sizes),
        "item_vocab_sizes": list(item_vocab.sizes),
        "user_train_oov_rates": train_rates,
        "user_val_oov_rates": val_rates,
        "user_test_oov_rates": test_rates,
        "item_oov_rates": item_rates,
        "user_vocab_sha256": sha256_of_vocab(user_vocab_path),
        "item_vocab_sha256": sha256_of_vocab(item_vocab_path),
    }
    oov_path = out_dir / "oov_rates.json"
    oov_path.write_text(json.dumps(oov_payload, indent=2) + "\n", encoding="utf-8")
    run.add_output(oov_path)
    logger.info("oov rates → %s", oov_path.relative_to(REPO_ROOT))
    logger.info(
        "user val any-level OOV rate: %.4f, test any-level: %.4f",
        val_rates["any_level_oov_rate"],
        test_rates["any_level_oov_rate"],
    )

    for split_name, rates in (("val", val_rates), ("test", test_rates)):
        for l in range(user_vocab.depth):
            r = rates[f"level_{l + 1}_oov_rate"]
            if r > 0.05:
                logger.warning(
                    "user %s OOV rate level %d = %.4f > 0.05 — document in findings",
                    split_name,
                    l + 1,
                    r,
                )

    logger.info("user_vocab_sha256 = %s", oov_payload["user_vocab_sha256"])
    logger.info("item_vocab_sha256 = %s", oov_payload["item_vocab_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
