"""Audio-centroid baseline: z_u = mean of normalized_embed over user's A2 prefix."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.data import (  # noqa: E402
    ITEM_EMBEDDINGS_PARQUET,
    USER_VECTORS_DIR,
    load_item_id_map,
    load_user_ids,
    resolve_split_parquet,
)
from src.sasrec.dataset import (  # noqa: E402
    load_prefix_sequences,
    load_user_sequences,
)


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_audio_matrix(item_id_map) -> np.ndarray:
    """Aligned (n_items, audio_dim) of L2-normalised audio embeddings."""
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


def _compute_centroids(
    sequences: dict[int, np.ndarray],
    eval_users: set[int],
    audio: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-user mean of audio embeddings over the user's prefix items."""
    uids_sorted = sorted(u for u in eval_users if u in sequences and sequences[u].shape[0] >= 1)
    out = np.zeros((len(uids_sorted), audio.shape[1]), dtype=np.float32)
    for i, uid in enumerate(uids_sorted):
        items = sequences[uid]
        out[i] = audio[items].mean(axis=0)
    return np.asarray(uids_sorted, dtype=np.int64), out


def main() -> None:
    split_set = "full"
    out_dir = USER_VECTORS_DIR / "audio_centroid"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"output: {out_dir}")

    item_map = load_item_id_map()
    audio = _load_audio_matrix(item_map)
    audio_dim = audio.shape[1]
    logger.info(f"audio matrix: {audio.shape} dtype={audio.dtype}")

    splits: dict[str, dict[int, np.ndarray]] = {
        "train": load_user_sequences(
            [resolve_split_parquet(split_set, "train")], item_map
        ),
        "val": load_prefix_sequences(split_set, "val", item_map),
        "test": load_prefix_sequences(split_set, "test", item_map),
    }

    for split_name, prefix_dict in splits.items():
        eval_users = set(load_user_ids(split_set, split_name).cpu().numpy().tolist())
        uids, vecs = _compute_centroids(prefix_dict, eval_users, audio)
        np.save(out_dir / f"{split_name}_user_ids.npy", uids)
        np.save(out_dir / f"{split_name}_vecs.npy", vecs)
        norms = np.linalg.norm(vecs, axis=1)
        logger.info(
            f"  {split_name}: vecs={vecs.shape}, n_users={uids.shape[0]}, "
            f"norm mean/std/min/max={norms.mean():.4f}/{norms.std():.4f}/"
            f"{norms.min():.4f}/{norms.max():.4f}"
        )

    np.save(out_dir / "item_matrix.npy", audio)
    logger.info(f"  item_matrix: {audio.shape} (= normalized_embed)")

    (out_dir / "extraction.json").write_text(
        json.dumps(
            {
                "pooling": "audio_centroid",
                "source": "yambda_normalized_embed",
                "audio_dim": int(audio_dim),
                "deterministic": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info(f"DONE. {out_dir}")


if __name__ == "__main__":
    main()
