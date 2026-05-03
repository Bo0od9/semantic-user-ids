"""Compatibility-table diagnostics + permuted-control sanity."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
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
RESULTS_DIR = REPO_ROOT / "results"

LOG2 = float(np.log(2.0))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out-csv",
        type=Path,
        default=RESULTS_DIR / "compatibility_diagnostics.csv",
    )
    p.add_argument("--no-permuted", action="store_true")
    p.add_argument("--alpha", type=float, default=1.0)
    return p.parse_args(argv)


def mean_lift_observed(table_npz_path: Path) -> tuple[float, dict[str, float]]:
    """``mean_lift_observed`` for a saved compatibility table."""
    z = np.load(table_npz_path)
    compat = z["compat"]
    count_gh = z["count_gh"]
    total = float(count_gh.sum())
    if total == 0:
        return 0.0, {
            "frac_positive": 0.0,
            "frac_strong_positive": 0.0,
            "compat_p95_abs": 0.0,
        }
    weighted = float((count_gh * compat).sum() / total)
    return weighted, {
        "frac_positive": float((compat > 0).mean()),
        "frac_strong_positive": float((compat >= LOG2).mean()),
        "compat_p95_abs": float(np.quantile(np.abs(compat), 0.95)),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    user_run = f"hskmeans_B16-8-8_m5_seed{args.seed}"
    item_run = f"hsk_content_B16-8-8_m5_seed{args.seed}"
    out_run = f"hsk_user_x_hsk_item_seed{args.seed}"
    compat_dir = COMPAT_DIR / out_run
    if not compat_dir.exists():
        logger.error("compat dir not found: %s", compat_dir)
        return 1

    out_csv = args.out_csv.resolve()
    with record_run(
        experiment_id="compat_diagnostics",
        seed=args.seed,
        config_path=str(compat_dir.relative_to(REPO_ROOT) / "metadata.json"),
        output_paths=[out_csv],
        input_artifacts=[compat_dir, USER_CODES_DIR / user_run, ITEM_CODES_DIR / item_run],
        notes=f"alpha={args.alpha},permuted={'no' if args.no_permuted else 'yes'}",
    ):
        return _diagnose(args, user_run, item_run, out_run, compat_dir, out_csv)


def _diagnose(args, user_run, item_run, out_run, compat_dir, out_csv) -> int:
    rows: list[dict[str, float | int | str]] = []
    table_paths = sorted(compat_dir.glob("compat_u*_i*.npz"))
    logger.info("scanning %d tables in %s", len(table_paths), compat_dir.relative_to(REPO_ROOT))

    real_tables: dict[tuple[int, int], dict[str, float]] = {}
    for path in table_paths:
        stem = path.stem
        parts = stem.split("_")
        du = int(parts[1][1:])
        di = int(parts[2][1:])
        weighted, stats = mean_lift_observed(path)
        real_tables[(du, di)] = {
            "mean_lift_observed": weighted,
            **stats,
        }
        logger.info(
            "real (du=%d, di=%d): mean_lift_observed=%.4f frac_pos=%.3f frac_strong=%.3f p95_abs=%.3f",
            du, di, weighted, stats["frac_positive"],
            stats["frac_strong_positive"], stats["compat_p95_abs"],
        )

    permuted_tables: dict[tuple[int, int], float] = {}
    if not args.no_permuted:
        logger.info("running permuted control")
        item_id_map = load_item_id_map()
        train_sequences = load_user_sequences(
            [resolve_split_parquet("full", "train")],
            item_id_map,
        )
        user_codes_all = np.load(USER_CODES_DIR / user_run / "train_codes.npy")
        user_ids_all = np.load(USER_CODES_DIR / user_run / "train_user_ids.npy")
        item_codes = np.load(ITEM_CODES_DIR / item_run / "item_codes.npy")
        seq_users = np.fromiter((int(u) for u in train_sequences.keys()), dtype=np.int64)
        common_users = np.array(
            sorted(set(seq_users.tolist()) & set(user_ids_all.tolist())),
            dtype=np.int64,
        )
        sub_sequences = {int(u): train_sequences[int(u)] for u in common_users.tolist()}
        M = build_user_item_matrix(
            sub_sequences, common_users, n_items=item_codes.shape[0]
        )
        uid_to_row = {int(u): i for i, u in enumerate(user_ids_all.tolist())}
        code_rows = np.asarray(
            [uid_to_row[int(u)] for u in common_users.tolist()],
            dtype=np.int64,
        )
        user_codes_real = user_codes_all[code_rows]
        rng = np.random.default_rng(int(args.seed))
        perm = rng.permutation(user_codes_real.shape[0])
        user_codes_permuted = user_codes_real[perm]
        for (du, di) in real_tables.keys():
            t = build_compatibility_table(
                user_codes=user_codes_permuted,
                item_codes=item_codes,
                M=M,
                du=du,
                di=di,
                alpha=float(args.alpha),
            )
            total = float(t.count_gh.sum())
            weighted = float((t.count_gh * t.compat).sum() / max(total, 1.0e-12))
            permuted_tables[(du, di)] = weighted
            logger.info(
                "perm (du=%d, di=%d): mean_lift_observed=%.4f", du, di, weighted
            )

    for (du, di), real_stats in sorted(real_tables.items()):
        row: dict[str, float | int | str] = {
            "run": out_run,
            "seed": int(args.seed),
            "du": du,
            "di": di,
            "alpha": float(args.alpha),
            **real_stats,
        }
        if (du, di) in permuted_tables:
            perm_lift = permuted_tables[(du, di)]
            row["mean_lift_observed_permuted"] = perm_lift
            row["delta_real_minus_permuted"] = real_stats["mean_lift_observed"] - perm_lift
        else:
            row["mean_lift_observed_permuted"] = None
            row["delta_real_minus_permuted"] = None
        rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    try:
        rel = out_csv.relative_to(REPO_ROOT)
    except ValueError:
        rel = out_csv
    logger.info("wrote %d rows → %s", len(rows), rel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
