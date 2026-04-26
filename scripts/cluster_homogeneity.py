"""Audio homogeneity of user clusters in ``z_u^content`` space."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402

from src.data import (  # noqa: E402
    ARTIFACTS_DIR,
    ITEM_EMBEDDINGS_PARQUET,
    load_item_id_map,
    resolve_split_parquet,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_audio_matrix(item_id_map) -> np.ndarray:
    df = (
        pl.scan_parquet(ITEM_EMBEDDINGS_PARQUET)
        .select("item_id", "normalized_embed")
        .collect()
    )
    raw_ids = df["item_id"].to_numpy().astype(np.int64)
    embeds_list = df["normalized_embed"].to_list()
    embeds = np.asarray(embeds_list, dtype=np.float32)
    dense = item_id_map.to_dense(raw_ids)
    aligned = np.zeros((item_id_map.n_items, embeds.shape[1]), dtype=np.float32)
    aligned[dense] = embeds
    return aligned


def compute_audio_profiles(split_set: str, cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per-user mean of normalized audio embeddings over train interactions."""
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached["split_set"].item() == split_set:
            logger.info(f"loaded audio profiles cache: {cache_path}")
            return cached["user_ids"], cached["profiles"]
        logger.info(f"cache mismatch (split_set), rebuilding {cache_path}")

    item_map = load_item_id_map()
    audio = _load_audio_matrix(item_map)
    logger.info(f"audio matrix: shape={audio.shape}")

    train_path = resolve_split_parquet(split_set, "train")
    df = (
        pl.scan_parquet(train_path)
        .select("uid", "item_id")
        .collect()
    )
    raw_items = df["item_id"].to_numpy().astype(np.int64)
    dense_items = item_map.to_dense(raw_items)
    uids = df["uid"].to_numpy().astype(np.int64)

    unique_uids, inverse = np.unique(uids, return_inverse=True)
    n_users = unique_uids.shape[0]
    n_dim = audio.shape[1]

    profiles = np.zeros((n_users, n_dim), dtype=np.float32)
    counts = np.zeros(n_users, dtype=np.int64)
    np.add.at(profiles, inverse, audio[dense_items])
    np.add.at(counts, inverse, 1)
    counts_safe = np.where(counts == 0, 1, counts)
    profiles = profiles / counts_safe[:, None]
    logger.info(f"audio profiles: {profiles.shape}, mean count/user={counts.mean():.1f}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        user_ids=unique_uids,
        profiles=profiles,
        split_set=np.array(split_set),
    )
    logger.info(f"cached → {cache_path}")
    return unique_uids, profiles


def _silhouette_safe(features: np.ndarray, labels: np.ndarray) -> float:
    n_clusters = np.unique(labels).shape[0]
    if n_clusters < 2 or features.shape[0] <= n_clusters:
        return float("nan")
    return float(silhouette_score(features, labels, metric="euclidean"))


def evaluate_directory(
    vectors_dir: Path,
    audio_user_ids: np.ndarray,
    audio_profiles: np.ndarray,
    ks: list[int],
    seed: int = 0,
) -> list[dict[str, object]]:
    """Cluster z_u from one extraction and score acoustic homogeneity."""
    z_uids = np.load(vectors_dir / "train_user_ids.npy").astype(np.int64)
    z_vecs = np.load(vectors_dir / "train_vecs.npy").astype(np.float32)

    z_idx = np.searchsorted(audio_user_ids, z_uids)
    matched = audio_user_ids[z_idx] == z_uids
    if not matched.all():
        missing = int((~matched).sum())
        logger.warning(
            f"{vectors_dir.name}: {missing} z-users not in audio cohort, dropped"
        )
        z_uids = z_uids[matched]
        z_vecs = z_vecs[matched]
        z_idx = z_idx[matched]
    audio_aligned = audio_profiles[z_idx]

    pooling = "unknown"
    extr_path = vectors_dir / "extraction.json"
    if extr_path.exists():
        pooling = json.loads(extr_path.read_text(encoding="utf-8")).get("pooling", "unknown")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(z_vecs)
        sil_audio = _silhouette_safe(audio_aligned, labels)
        sil_z = _silhouette_safe(z_vecs, labels)

        rand_labels = rng.integers(0, k, size=labels.shape[0])
        sil_audio_rand = _silhouette_safe(audio_aligned, rand_labels)

        sizes = np.bincount(labels, minlength=k)
        rows.append(
            {
                "vectors_dir": vectors_dir.name,
                "pooling": pooling,
                "n_users": int(z_uids.shape[0]),
                "k": int(k),
                "silhouette_audio": sil_audio,
                "silhouette_audio_random_labels": sil_audio_rand,
                "silhouette_z_self": sil_z,
                "cluster_sizes_min": int(sizes.min()),
                "cluster_sizes_max": int(sizes.max()),
                "cluster_sizes_std": float(sizes.std(ddof=1)) if k > 1 else 0.0,
            }
        )
        logger.info(
            f"{vectors_dir.name} k={k}: sil_audio={sil_audio:.4f} "
            f"sil_audio_rand={sil_audio_rand:.4f} sil_z_self={sil_z:.4f} "
            f"sizes=[{sizes.min()}…{sizes.max()}]"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--split-set", type=str, default="full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--cache", type=Path,
        default=ARTIFACTS_DIR / "audio_profiles_train.npz",
    )
    parser.add_argument(
        "--out", type=Path, required=True,
        help="Output CSV with one row per (vectors_dir, k).",
    )
    args = parser.parse_args()

    audio_user_ids, audio_profiles = compute_audio_profiles(args.split_set, args.cache)

    all_rows: list[dict[str, object]] = []
    for vd in args.vectors_dirs:
        all_rows.extend(
            evaluate_directory(vd, audio_user_ids, audio_profiles, args.ks, seed=args.seed)
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(all_rows).write_csv(args.out)
    logger.info(f"DONE. {len(all_rows)} rows → {args.out}")


if __name__ == "__main__":
    main()
