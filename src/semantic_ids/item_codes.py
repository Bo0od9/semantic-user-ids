"""Item-side HSK-Means semantic IDs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from research.hskmeans.model import HSKMeansQuantizer
from research.hskmeans.trainer import (
    HSKMeansFitResult,
    HSKMeansTrainerConfig,
    fit_hskmeans,
)
from src.data.dataset import ItemIdMap
from src.data.paths import ITEM_EMBEDDINGS_PARQUET


def _l2_normalize(x: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, eps)


def load_item_audio_embeddings(item_id_map: ItemIdMap) -> np.ndarray:
    """Return dense-indexed ``(n_items, 128)`` L2-normed audio embeddings."""
    lf = pl.scan_parquet(ITEM_EMBEDDINGS_PARQUET).select("item_id", "normalized_embed")
    df = lf.collect()
    raw_ids = df["item_id"].to_numpy().astype(np.int64)
    raw_in_map = np.isin(raw_ids, item_id_map.dense_to_raw)
    if not raw_in_map.all():
        raw_ids = raw_ids[raw_in_map]
    dense_ids = item_id_map.to_dense(raw_ids)
    vecs_list = df["normalized_embed"].to_list()
    vecs = np.vstack(vecs_list).astype(np.float32)
    if not raw_in_map.all():
        vecs = vecs[raw_in_map]
    n_items = int(item_id_map.n_items)
    out = np.zeros((n_items, vecs.shape[1]), dtype=np.float32)
    out[dense_ids] = vecs
    n_zero = int((np.linalg.norm(out, axis=-1) == 0).sum())
    if n_zero > 0:
        pass
    return _l2_normalize(out)


@dataclass
class ItemCodeBuildResult:
    """Output of :func:`build_item_hsk_codes`."""

    codes: np.ndarray
    embeddings: np.ndarray
    fit_result: HSKMeansFitResult
    branching: tuple[int, ...]
    min_cluster_size: int
    seed: int
    source: str

    @property
    def n_items(self) -> int:
        return int(self.codes.shape[0])

    @property
    def D(self) -> int:
        return int(self.codes.shape[1])

    @property
    def code_vocab_size(self) -> int:
        return int(self.fit_result.code_vocab_size)


def build_item_hsk_codes(
    embeddings: np.ndarray,
    *,
    branching: tuple[int, ...] | list[int] = (16, 8, 8),
    min_cluster_size: int = 5,
    seed: int = 42,
    n_init: int = 5,
    max_iter: int = 100,
    source: str = "yambda_normalized_embed_128d",
) -> ItemCodeBuildResult:
    """Fit HSK-Means on item embeddings and return codes + metadata."""
    arr = np.ascontiguousarray(embeddings.astype(np.float32, copy=False))
    assert arr.ndim == 2, f"embeddings must be 2-D, got {arr.shape}"
    n_items, d = arr.shape
    branching_list = [int(k) for k in branching]
    model = HSKMeansQuantizer(d=d, branching=branching_list)
    cfg = HSKMeansTrainerConfig(
        seed=int(seed),
        n_init=int(n_init),
        max_iter=int(max_iter),
        min_cluster_size=int(min_cluster_size),
        log_every_level=True,
    )
    fit_result = fit_hskmeans(model, arr, cfg)
    with torch.no_grad():
        codes = (
            model.encode(torch.from_numpy(arr).to(torch.float32))
            .cpu()
            .numpy()
            .astype(np.int64)
        )
    return ItemCodeBuildResult(
        codes=codes,
        embeddings=arr,
        fit_result=fit_result,
        branching=tuple(branching_list),
        min_cluster_size=int(min_cluster_size),
        seed=int(seed),
        source=source,
    )


def save_item_hsk_codes(out_dir: Path | str, result: ItemCodeBuildResult) -> Path:
    """Save ``item_codes.npy``, ``item_ids.npy`` and ``extraction.json``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.save(out_path / "item_codes.npy", result.codes)
    np.save(out_path / "item_ids.npy", np.arange(result.n_items, dtype=np.int64))
    np.save(out_path / "item_embeddings.npy", result.embeddings)
    branching_tag = "-".join(str(k) for k in result.branching)
    metadata = {
        "kind": "item_codes",
        "tokenizer": "hskmeans",
        "source": result.source,
        "n_items": result.n_items,
        "d": int(result.embeddings.shape[1]),
        "D": result.D,
        "branching": list(result.branching),
        "branching_tag": branching_tag,
        "min_cluster_size": result.min_cluster_size,
        "seed": result.seed,
        "nodes_per_level": list(result.fit_result.nodes_per_level),
        "code_vocab_size": result.code_vocab_size,
        "leaf_vocab_size": int(result.fit_result.leaf_vocab_size),
        "effective_branching_per_level": list(
            result.fit_result.effective_branching_per_level
        ),
        "train_recon_mse": float(result.fit_result.train_recon_mse),
        "train_mean_cos": float(result.fit_result.train_mean_cos),
    }
    with (out_path / "extraction.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
    return out_path


def default_run_name(
    *,
    branching: tuple[int, ...] | list[int],
    min_cluster_size: int,
    seed: int,
    prefix: str = "hsk_content",
) -> str:
    """Canonical artifact directory name for an item-codes run."""
    tag = "-".join(str(k) for k in branching)
    return f"{prefix}_B{tag}_m{int(min_cluster_size)}_seed{int(seed)}"


__all__ = [
    "ItemCodeBuildResult",
    "build_item_hsk_codes",
    "default_run_name",
    "load_item_audio_embeddings",
    "save_item_hsk_codes",
]
