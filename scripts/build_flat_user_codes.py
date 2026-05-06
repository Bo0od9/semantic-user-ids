"""Build user-side flat / PQ / PCA-then-flat semantic codes."""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.quantization.flat import (  # noqa: E402
    FlatKMeansQuantizer,
    PCAKMeansQuantizer,
    PQQuantizer,
    save_user_codes_layout,
)
from src.utils.seed import set_seed  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


USER_VECTORS_DIR = REPO_ROOT / "artifacts" / "user_vectors"
USER_CODES_DIR = REPO_ROOT / "artifacts" / "user_codes"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scheme",
        required=True,
        choices=["flat_kmeans", "pq", "pca_kmeans"],
        help="Quantizer family.",
    )
    p.add_argument("--K", type=int, default=4096, help="Centroids per codebook.")
    p.add_argument("--M", type=int, default=3, help="PQ sub-vector count (PQ only).")
    p.add_argument(
        "--pca-dim", type=int, default=16, help="PCA target dim (pca_kmeans only)."
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--source-run",
        type=str,
        default=None,
        help="Override source run (default: sasrec_content_seed{seed}_mean).",
    )
    p.add_argument(
        "--out-run",
        type=str,
        default=None,
        help="Override output run name (default: canonical from scheme + params + seed).",
    )
    p.add_argument(
        "--n-init",
        type=int,
        default=5,
        help="k-means n_init (default 5, matches HSK convention).",
    )
    p.add_argument(
        "--max-iter",
        type=int,
        default=300,
        help="k-means max_iter (default 300, sklearn default).",
    )
    return p.parse_args(argv)


def _default_run_name(args: argparse.Namespace) -> str:
    if args.scheme == "flat_kmeans":
        return f"flat_kmeans_K{args.K}_seed{args.seed}"
    if args.scheme == "pq":
        return f"pq_M{args.M}K{args.K}_seed{args.seed}"
    if args.scheme == "pca_kmeans":
        return f"pca{args.pca_dim}_kmeans_K{args.K}_seed{args.seed}"
    raise ValueError(f"unknown scheme: {args.scheme}")


def _load_split(source_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    vecs = np.load(source_dir / f"{split}_vecs.npy")
    ids = np.load(source_dir / f"{split}_user_ids.npy")
    assert vecs.shape[0] == ids.shape[0], (
        f"{split}: vecs/ids length mismatch ({vecs.shape[0]} vs {ids.shape[0]})"
    )
    return vecs, ids


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(int(args.seed), cudnn_deterministic=True)
    source_run = args.source_run or f"sasrec_content_seed{args.seed}_mean"
    source_dir = USER_VECTORS_DIR / source_run
    if not source_dir.exists():
        logger.error("source dir not found: %s", source_dir)
        return 2
    out_run = args.out_run or _default_run_name(args)
    out_dir = USER_CODES_DIR / out_run

    train_vecs, train_ids = _load_split(source_dir, "train")
    val_vecs, val_ids = _load_split(source_dir, "val")
    test_vecs, test_ids = _load_split(source_dir, "test")
    logger.info(
        "loaded vectors | train=%s val=%s test=%s | source=%s",
        train_vecs.shape, val_vecs.shape, test_vecs.shape, source_run,
    )

    t0 = time.time()
    if args.scheme == "flat_kmeans":
        q: FlatKMeansQuantizer | PQQuantizer | PCAKMeansQuantizer = FlatKMeansQuantizer(
            K=args.K, seed=args.seed, n_init=args.n_init, max_iter=args.max_iter
        )
    elif args.scheme == "pq":
        q = PQQuantizer(
            M=args.M, K=args.K, seed=args.seed, n_init=args.n_init, max_iter=args.max_iter
        )
    else:
        q = PCAKMeansQuantizer(
            pca_dim=args.pca_dim,
            K=args.K,
            seed=args.seed,
            n_init=args.n_init,
            max_iter=args.max_iter,
        )
    q.fit(train_vecs)
    fit_seconds = time.time() - t0
    summary = q.fit_summary
    assert summary is not None
    logger.info(
        "fit DONE | scheme=%s K=%d D=%d bits=%d MSE=%.6f cos=%.4f time=%.1fs",
        summary.kind, summary.K, summary.D, summary.bit_budget,
        summary.train_recon_mse, summary.train_mean_cos, fit_seconds,
    )

    train_codes = q.encode(train_vecs)
    val_codes = q.encode(val_vecs)
    test_codes = q.encode(test_vecs)

    metadata = {
        "kind": "user_codes",
        "tokenizer": summary.kind,
        "source_run": source_run,
        "out_run": out_run,
        "seed": int(args.seed),
        "n_codebooks": int(summary.n_codebooks),
        "K": int(summary.K),
        "D": int(summary.D),
        "bit_budget": int(summary.bit_budget),
        "n_train_users": int(train_codes.shape[0]),
        "n_val_users": int(val_codes.shape[0]),
        "n_test_users": int(test_codes.shape[0]),
        "input_dim": int(train_vecs.shape[1]),
        "train_recon_mse": float(summary.train_recon_mse),
        "train_mean_cos": float(summary.train_mean_cos),
        "fit_wallclock_seconds": float(fit_seconds),
        "extra": dict(summary.extra),
        "args": {
            "scheme": args.scheme,
            "K": args.K,
            "M": args.M if args.scheme == "pq" else None,
            "pca_dim": args.pca_dim if args.scheme == "pca_kmeans" else None,
            "n_init": args.n_init,
            "max_iter": args.max_iter,
            "seed": args.seed,
        },
    }

    save_user_codes_layout(
        out_dir,
        train_codes=train_codes,
        val_codes=val_codes,
        test_codes=test_codes,
        train_user_ids=train_ids,
        val_user_ids=val_ids,
        test_user_ids=test_ids,
        metadata=metadata,
    )
    train_sha = _sha256(out_dir / "train_codes.npy")
    logger.info(
        "DONE | out=%s train_codes SHA256=%s",
        out_dir.relative_to(REPO_ROOT), train_sha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
