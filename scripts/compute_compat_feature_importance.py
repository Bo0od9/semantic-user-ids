"""Feature importance for the compatibility CatBoost models."""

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
from catboost import CatBoostClassifier  # noqa: E402

from src.data import RESULTS_DIR, SAVED_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--variant", type=str, default="compat_real")
    p.add_argument("--preset", type=str, default="compat_strong")
    p.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR / "sprint2_feature_importance.csv",
    )
    p.add_argument(
        "--importance-type",
        type=str,
        default="PredictionValuesChange",
        help="CatBoost feature-importance type. Default: PredictionValuesChange.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        run_dir = (
            SAVED_DIR
            / f"catboost_compat_{args.preset}_{args.variant}_seed{seed}"
        )
        cbm = run_dir / "model.cbm"
        if not cbm.exists():
            logger.error("missing model: %s", cbm)
            return 1
        model = CatBoostClassifier()
        model.load_model(str(cbm))
        names = list(model.feature_names_)
        imps = np.asarray(
            model.get_feature_importance(type=args.importance_type),
            dtype=np.float64,
        )
        if len(names) != imps.shape[0]:
            logger.error(
                "feature name/importance shape mismatch for seed %d: %d vs %d",
                seed, len(names), imps.shape[0],
            )
            return 1
        order = np.argsort(-imps, kind="stable")
        rank_by_idx = np.empty(imps.shape[0], dtype=np.int64)
        rank_by_idx[order] = np.arange(1, imps.shape[0] + 1)
        for i, name in enumerate(names):
            rows.append(
                {
                    "seed": int(seed),
                    "feature_name": name,
                    "importance": float(imps[i]),
                    "rank_within_seed": int(rank_by_idx[i]),
                }
            )
        logger.info(
            "seed=%d n_features=%d top1=%s (%.4f)",
            seed, len(names), names[order[0]], float(imps[order[0]]),
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["seed", "feature_name", "importance", "rank_within_seed"]
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("wrote %d rows → %s", len(rows), args.out.relative_to(REPO_ROOT))

    by_feat: dict[str, list[tuple[float, int]]] = {}
    for r in rows:
        by_feat.setdefault(str(r["feature_name"]), []).append(
            (float(r["importance"]), int(r["rank_within_seed"]))
        )
    summary: list[tuple[str, float, float, float]] = []
    for name, vals in by_feat.items():
        imps_arr = np.asarray([v[0] for v in vals], dtype=np.float64)
        ranks_arr = np.asarray([v[1] for v in vals], dtype=np.float64)
        summary.append(
            (
                name,
                float(imps_arr.mean()),
                float(imps_arr.std()),
                float(ranks_arr.mean()),
            )
        )
    summary.sort(key=lambda r: -r[1])
    print()
    print("=== Feature importance summary (mean across seeds) ===")
    print(f"{'feature_name':<28} {'mean_imp':>10} {'std':>10} {'mean_rank':>10}")
    for name, mean_imp, std, mean_rank in summary:
        marker = "  ← compat" if name.startswith("x_compat_") else ""
        print(f"{name:<28} {mean_imp:>10.4f} {std:>10.4f} {mean_rank:>10.2f}{marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
