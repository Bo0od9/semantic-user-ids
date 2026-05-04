"""User-item interaction features for the CatBoost ranker."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

from ..data import REPO_ROOT, ItemIdMap
from ..semantic_stats.compatibility import (
    loo_safe_user_listens,
    smoothed_loo_lift_block,
)
from .sasrec_scores import SasrecScoreProvider

logger = logging.getLogger(__name__)


ALL_FEATURE_FAMILIES: tuple[str, ...] = (
    "audio_dot",
    "content_dot",
    "content_cos",
    "zq_dot",
    "zq_cos",
    "codemf_score",
    "hsk_prefix2_count",
    "hsk_prefix2_distinct",
    "hsk_prefix2_rank_inv",
    "hsk_prefix3_count",
    "hsk_prefix3_distinct",
    "hsk_prefix3_rank_inv",
    "compat_u1_i1",
    "compat_u1_i2",
    "compat_u1_i3",
    "compat_u2_i1",
    "compat_u2_i2",
    "compat_u2_i3",
    "compat_u3_i1",
    "compat_u3_i2",
    "compat_u3_i3",
    "prefix_user_L1",
    "prefix_user_L2",
    "prefix_user_L3",
    "prefix_item_L1",
    "prefix_item_L2",
    "prefix_item_L3",
    "sasrec_score",
)


CATEGORICAL_FEATURES: frozenset[str] = frozenset(
    {
        "prefix_user_L1",
        "prefix_user_L2",
        "prefix_user_L3",
        "prefix_item_L1",
        "prefix_item_L2",
        "prefix_item_L3",
    }
)


def cat_feature_indices(active_features: tuple[str, ...]) -> list[int]:
    """Return positions of categorical (nominal) features in ``active_features``."""
    return [
        i for i, f in enumerate(active_features) if f in CATEGORICAL_FEATURES
    ]


PRESETS: dict[str, tuple[str, ...]] = {
    "stats_only": (),
    "content_int": ("content_dot", "content_cos"),
    "audio_int": ("audio_dot",),
    "zq_int": ("zq_dot", "zq_cos"),
    "hsk_int": (
        "hsk_prefix2_count",
        "hsk_prefix2_distinct",
        "hsk_prefix2_rank_inv",
        "hsk_prefix3_count",
        "hsk_prefix3_distinct",
        "hsk_prefix3_rank_inv",
    ),
    "codemf_int": ("codemf_score",),
    "all_semantic": (
        "content_dot",
        "content_cos",
        "zq_dot",
        "zq_cos",
        "codemf_score",
        "hsk_prefix2_count",
        "hsk_prefix2_distinct",
        "hsk_prefix2_rank_inv",
        "hsk_prefix3_count",
        "hsk_prefix3_distinct",
        "hsk_prefix3_rank_inv",
    ),
    "compat_strong": (
        "compat_u3_i3",
        "compat_u2_i3",
        "compat_u3_i2",
    ),
    "compat_full": (
        "compat_u1_i1",
        "compat_u1_i2",
        "compat_u1_i3",
        "compat_u2_i1",
        "compat_u2_i2",
        "compat_u2_i3",
        "compat_u3_i1",
        "compat_u3_i2",
        "compat_u3_i3",
    ),
    "all_semantic_compat": (
        "content_dot",
        "content_cos",
        "zq_dot",
        "zq_cos",
        "codemf_score",
        "hsk_prefix2_count",
        "hsk_prefix2_distinct",
        "hsk_prefix2_rank_inv",
        "hsk_prefix3_count",
        "hsk_prefix3_distinct",
        "hsk_prefix3_rank_inv",
        "compat_u3_i3",
        "compat_u2_i3",
        "compat_u3_i2",
    ),
    "compat_strong_prefix": (
        "compat_u3_i3",
        "compat_u2_i3",
        "compat_u3_i2",
        "prefix_user_L1",
        "prefix_user_L2",
        "prefix_user_L3",
        "prefix_item_L1",
        "prefix_item_L2",
        "prefix_item_L3",
    ),
    "prefix_only": (
        "prefix_user_L1",
        "prefix_user_L2",
        "prefix_user_L3",
        "prefix_item_L1",
        "prefix_item_L2",
        "prefix_item_L3",
    ),
    "compat_flat_strong": (
        "compat_u1_i1",
        "compat_u1_i2",
        "compat_u1_i3",
    ),
    "compat_pq_strong": (
        "compat_u1_i3",
        "compat_u2_i3",
        "compat_u3_i3",
    ),
    "compat_pq_strong_M2": (
        "compat_u1_i3",
        "compat_u2_i3",
        "compat_u2_i1",
    ),
    "sasrec_only": ("sasrec_score",),
    "sasrec_strong": (
        "sasrec_score",
        "compat_u3_i3",
        "compat_u2_i3",
        "compat_u3_i2",
    ),
    "compat_adaptive": (
        "compat_u1_i1",
        "compat_u1_i2",
        "compat_u1_i3",
        "compat_u2_i1",
        "compat_u2_i2",
        "compat_u2_i3",
        "compat_u3_i1",
        "compat_u3_i2",
        "compat_u3_i3",
        "prefix_user_L1",
        "prefix_user_L2",
        "prefix_user_L3",
        "prefix_item_L1",
        "prefix_item_L2",
        "prefix_item_L3",
    ),
}


@dataclasses.dataclass(frozen=True)
class InteractionConfig:
    """All artefact paths and identifiers needed for interaction features."""

    seed: int
    sasrec_content_run: str
    audio_centroid_run: str
    rqvae_run: str
    codemf_run: str
    hskmeans_run: str
    permute_features: bool = False
    compat_run: str | None = None
    compat_permute_user: bool = False
    compat_permute_item: bool = False
    compat_random_hash_item: bool = False
    compat_random_hash_user: bool = False
    prefix_vocab_run: str | None = None
    item_codes_run: str | None = None
    sasrec_id_run: str | None = None
    use_a2_listens: bool = False
    sasrec_score_state_source: Literal["split_aware", "legacy_first_available"] = (
        "split_aware"
    )

    @property
    def variant_tag(self) -> str:
        return "permuted" if self.permute_features else "real"

    @property
    def compat_variant_tag(self) -> str:
        """Tag describing which compat-side control (if any) is enabled."""
        if self.compat_permute_user:
            return "permuted_user"
        if self.compat_random_hash_user:
            return "random_hash_user"
        if self.compat_permute_item:
            return "permuted_item"
        if self.compat_random_hash_item:
            return "random_hash_item"
        return "real"

    def __post_init__(self) -> None:
        active = sum(
            int(x)
            for x in (
                self.compat_permute_user,
                self.compat_permute_item,
                self.compat_random_hash_item,
                self.compat_random_hash_user,
            )
        )
        if active > 1:
            raise ValueError(
                "InteractionConfig: compat_permute_user / compat_permute_item / "
                "compat_random_hash_item / compat_random_hash_user are mutually "
                f"exclusive; {active} were enabled."
            )


def _load_user_vec_artifact(run_name: str, all_uids: np.ndarray) -> np.ndarray:
    """Build the ``(n_users, d)`` user-vector matrix in user-id order."""
    base = REPO_ROOT / "artifacts" / "user_vectors" / run_name
    if not base.exists():
        raise FileNotFoundError(f"User vectors not found: {base}")

    splits = ("test", "val", "train")
    vec_by_uid: dict[int, np.ndarray] = {}
    d: int | None = None
    for split in splits:
        vec_path = base / f"{split}_vecs.npy"
        uid_path = base / f"{split}_user_ids.npy"
        if not (vec_path.exists() and uid_path.exists()):
            continue
        vecs = np.load(vec_path).astype(np.float32)
        uids = np.load(uid_path).astype(np.int64)
        assert vecs.shape[0] == uids.shape[0]
        if d is None:
            d = int(vecs.shape[1])
        for uid, vec in zip(uids.tolist(), vecs, strict=True):
            if int(uid) not in vec_by_uid:
                vec_by_uid[int(uid)] = vec

    if d is None:
        raise RuntimeError(f"No user-vector splits in {base}")

    out = np.zeros((len(all_uids), d), dtype=np.float32)
    missing = 0
    for i, uid in enumerate(all_uids.tolist()):
        if int(uid) in vec_by_uid:
            out[i] = vec_by_uid[int(uid)]
        else:
            missing += 1
    if missing:
        raise RuntimeError(f"{missing} uids missing in {run_name}")
    return out


def _load_item_audio_matrix(item_id_map: ItemIdMap) -> np.ndarray:
    """Return the ``(n_items, 128)`` normalised audio embeddings aligned to dense item ids."""
    from ..data import ITEM_EMBEDDINGS_PARQUET

    df = pl.scan_parquet(ITEM_EMBEDDINGS_PARQUET).select(
        "item_id", "normalized_embed"
    ).collect()
    raw_ids = df["item_id"].to_numpy().astype(np.int64)
    mask = np.isin(raw_ids, item_id_map.dense_to_raw)
    raw_ids = raw_ids[mask]
    emb_list = [
        row for row, keep in zip(df["normalized_embed"].to_list(), mask.tolist(), strict=True)
        if keep
    ]
    emb = np.asarray(emb_list, dtype=np.float32)
    dense = item_id_map.to_dense(raw_ids)
    out = np.zeros((item_id_map.n_items, emb.shape[1]), dtype=np.float32)
    out[dense] = emb
    return out


def _load_item_content_matrix(run_name: str) -> np.ndarray:
    """SASRec-Content item matrix aligned to dense item id."""
    base = REPO_ROOT / "artifacts" / "user_vectors" / run_name / "item_matrix.npy"
    return np.load(base).astype(np.float32)


def _load_sasrec_id_item_matrix(run_name: str, item_id_map: ItemIdMap) -> np.ndarray:
    """SASRec-ID item matrix aligned to dense item_id (Block D D1)."""
    base = REPO_ROOT / "artifacts" / "user_vectors" / run_name / "item_matrix.npy"
    if not base.exists():
        raise FileNotFoundError(f"SASRec-ID item_matrix not found: {base}")
    item_matrix = np.load(base).astype(np.float32)
    if item_matrix.shape[0] != item_id_map.n_items:
        raise RuntimeError(
            f"SASRec-ID item_matrix has {item_matrix.shape[0]} rows but "
            f"item_id_map has {item_id_map.n_items} dense items."
        )
    return item_matrix


def _reconstruct_zq_from_rqvae(
    user_codes: np.ndarray,
    rqvae_run: str,
) -> np.ndarray:
    """``z_q_u = sum_d codebook_d[c_d^u]`` — equivalent to ``RQVAE.reconstruct``."""
    ckpt_path = REPO_ROOT / "saved" / rqvae_run / "model_best.pth"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    codebooks: list[np.ndarray] = []
    d = 0
    for key in sorted(sd.keys()):
        if key.endswith(".codebook"):
            cb = sd[key].cpu().numpy().astype(np.float32)
            codebooks.append(cb)
            d = int(cb.shape[1])
    if len(codebooks) != user_codes.shape[1]:
        raise RuntimeError(
            f"RQ-VAE checkpoint has {len(codebooks)} levels but codes have D={user_codes.shape[1]}"
        )
    z_q = np.zeros((user_codes.shape[0], d), dtype=np.float32)
    for level, cb in enumerate(codebooks):
        z_q += cb[user_codes[:, level]]
    return z_q


def _load_codemf_matrices(run_name: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return ``(item_matrix (n_items+1, d), tables [(K, d)] * D)`` from a CodeMF run."""
    ckpt_path = REPO_ROOT / "saved" / run_name / "model_best.pth"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    item_w = sd["item_encoder.emb.weight"].cpu().numpy().astype(np.float32)
    tables: list[np.ndarray] = []
    i = 0
    while True:
        key = f"tables.{i}.weight"
        if key not in sd:
            break
        tables.append(sd[key].cpu().numpy().astype(np.float32))
        i += 1
    if not tables:
        raise RuntimeError(f"CodeMF tables not found in {ckpt_path}")
    return item_w, tables


@dataclasses.dataclass(frozen=True)
class _CompatPack:
    """Bundle of per-(du, di) artifacts needed by ``compat_u*_i*`` features."""

    compat: np.ndarray
    user_group_per_row: np.ndarray
    real_user_group_per_row: np.ndarray
    item_group_per_item: np.ndarray
    count_gh: np.ndarray
    count_g: np.ndarray
    count_h: np.ndarray
    n_total: float
    alpha: float
    user_listens_per_item_group: np.ndarray


def _parse_compat_feature_name(name: str) -> tuple[int, int]:
    """``compat_u{du}_i{di}`` → ``(du, di)``."""
    assert name.startswith("compat_u"), f"not a compat feature name: {name!r}"
    parts = name.split("_")
    assert len(parts) == 3 and parts[0] == "compat", (
        f"unexpected compat feature name shape: {name!r}"
    )
    return int(parts[1][1:]), int(parts[2][1:])


def _row_normalize(matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm = np.maximum(norm, eps)
    return (matrix / norm).astype(np.float32)


def _apply_uid_stable_permutation(
    matrix: np.ndarray, permute_seed: int
) -> np.ndarray:
    rng = np.random.default_rng(permute_seed)
    perm = rng.permutation(matrix.shape[0])
    return matrix[perm].copy()


def _build_user_listens(
    train_parquet: Path,
    item_id_map: ItemIdMap,
    all_uids: np.ndarray,
    extra_parquets: list[Path] | None = None,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """``(n_users, n_items)`` CSRs: total listens (count) and 0/1 listened (distinct)."""
    parquets = [train_parquet] + list(extra_parquets or [])
    if len(parquets) == 1:
        df = pl.scan_parquet(parquets[0]).select("uid", "item_id").collect()
    else:
        df = pl.concat([
            pl.scan_parquet(p).select("uid", "item_id") for p in parquets
        ]).collect()
    uids = df["uid"].to_numpy().astype(np.int64)
    raw_items = df["item_id"].to_numpy().astype(np.int64)
    keep = np.isin(raw_items, item_id_map.dense_to_raw)
    uids = uids[keep]
    raw_items = raw_items[keep]
    items = item_id_map.to_dense(raw_items)

    max_uid = int(max(uids.max() if uids.size else 0, int(all_uids.max())))
    uid_lut = np.full(max_uid + 1, -1, dtype=np.int64)
    uid_lut[all_uids] = np.arange(all_uids.shape[0], dtype=np.int64)
    rows = uid_lut[uids]
    keep_r = rows >= 0
    rows = rows[keep_r]
    items = items[keep_r]

    n_users = int(all_uids.shape[0])
    n_items = int(item_id_map.n_items)
    count_data = np.ones(rows.size, dtype=np.float32)
    count_csr = sp.coo_matrix(
        (count_data, (rows, items)), shape=(n_users, n_items)
    ).tocsr()
    distinct = count_csr.copy()
    distinct.data = (distinct.data > 0).astype(np.float32)
    distinct.eliminate_zeros()
    return count_csr, distinct


def _build_prefix_popularity(
    train_parquet: Path,
    item_id_map: ItemIdMap,
    all_uids: np.ndarray,
    user_groups: np.ndarray,
    n_groups: int,
    extra_parquets: list[Path] | None = None,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """Compute per-(group, item) count and other prefix popularity matrices."""
    parquets = [train_parquet] + list(extra_parquets or [])
    if len(parquets) == 1:
        df = (
            pl.scan_parquet(parquets[0])
            .select("uid", "item_id")
            .collect()
        )
    else:
        df = pl.concat([
            pl.scan_parquet(p).select("uid", "item_id") for p in parquets
        ]).collect()
    uids = df["uid"].to_numpy().astype(np.int64)
    raw_items = df["item_id"].to_numpy().astype(np.int64)
    keep = np.isin(raw_items, item_id_map.dense_to_raw)
    uids = uids[keep]
    raw_items = raw_items[keep]
    items = item_id_map.to_dense(raw_items)

    uid_to_group: dict[int, int] = {
        int(uid): int(g) for uid, g in zip(all_uids.tolist(), user_groups.tolist(), strict=True)
    }
    max_uid = int(uids.max()) if uids.size > 0 else 0
    uid_lut = np.full(max(max_uid + 1, int(all_uids.max()) + 1), -1, dtype=np.int64)
    uid_lut[all_uids] = user_groups.astype(np.int64)
    groups = uid_lut[uids]
    keep_g = groups >= 0
    groups = groups[keep_g]
    uids = uids[keep_g]
    items = items[keep_g]

    n_items = item_id_map.n_items
    data_count = np.ones(groups.size, dtype=np.float32)
    count_csr = sp.coo_matrix(
        (data_count, (groups, items)), shape=(n_groups, n_items)
    ).tocsr()

    pair_key = groups.astype(np.int64) * n_items + items.astype(np.int64)
    order = np.argsort(pair_key, kind="stable")
    pair_key_sorted = pair_key[order]
    uids_sorted = uids[order]
    new_pair = np.concatenate(([True], pair_key_sorted[1:] != pair_key_sorted[:-1]))
    distinct_count = np.zeros(int(np.sum(new_pair)), dtype=np.int64)
    pair_groups = np.zeros(distinct_count.size, dtype=np.int64)
    pair_items = np.zeros(distinct_count.size, dtype=np.int64)
    block_starts = np.flatnonzero(new_pair)
    block_ends = np.append(block_starts[1:], pair_key_sorted.size)
    for i, (s, e) in enumerate(zip(block_starts, block_ends, strict=True)):
        block_uids = uids_sorted[s:e]
        distinct_count[i] = np.unique(block_uids).size
        pk = pair_key_sorted[s]
        pair_groups[i] = pk // n_items
        pair_items[i] = pk % n_items
    distinct_csr = sp.coo_matrix(
        (distinct_count.astype(np.float32), (pair_groups, pair_items)),
        shape=(n_groups, n_items),
    ).tocsr()

    rank_csr = sp.lil_matrix((n_groups, n_items), dtype=np.float32)
    distinct_lil = distinct_csr.tolil(copy=False)
    for g in range(n_groups):
        row = distinct_lil.rows[g]
        if not row:
            continue
        vals = np.asarray(distinct_lil.data[g], dtype=np.float32)
        items_in_g = np.asarray(row, dtype=np.int64)
        order_g = np.lexsort((items_in_g, -vals))
        ranks = np.empty(items_in_g.size, dtype=np.float32)
        ranks[order_g] = np.arange(1, items_in_g.size + 1, dtype=np.float32)
        rank_csr.rows[g] = items_in_g.tolist()
        rank_csr.data[g] = (1.0 / (ranks + 1.0)).tolist()
    rank_csr = rank_csr.tocsr()

    return count_csr, distinct_csr, rank_csr


class InteractionFeatureBuilder:
    """Holds all artefacts for interaction features and computes per-pair values."""

    def __init__(
        self,
        cfg: InteractionConfig,
        active_features: tuple[str, ...],
        all_uids: np.ndarray,
        user_codes_rqvae: np.ndarray,
        user_codes_hsk: np.ndarray,
        item_id_map: ItemIdMap,
        train_parquet: Path,
        permute_seed: int = 42,
        val_parquet: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.active_features: tuple[str, ...] = tuple(active_features)
        for f in self.active_features:
            if f not in ALL_FEATURE_FAMILIES:
                raise ValueError(f"Unknown interaction feature {f!r}")

        self.n_users = int(all_uids.shape[0])
        self.n_items = int(item_id_map.n_items)
        self.all_uids = all_uids.astype(np.int64)

        audio_user: np.ndarray | None = None
        item_audio: np.ndarray | None = None
        item_audio_norm: np.ndarray | None = None
        if "audio_dot" in self.active_features:
            audio_user = _load_user_vec_artifact(cfg.audio_centroid_run, all_uids)
            item_audio = _load_item_audio_matrix(item_id_map)
            audio_user = _row_normalize(audio_user)
            item_audio_norm = _row_normalize(item_audio)
            if cfg.permute_features:
                audio_user = _apply_uid_stable_permutation(audio_user, permute_seed)
        self._audio_user = audio_user
        self._item_audio = item_audio_norm

        need_content = bool({"content_dot", "content_cos"} & set(self.active_features))
        need_zq = bool({"zq_dot", "zq_cos"} & set(self.active_features))
        item_content: np.ndarray | None = None
        item_content_norm: np.ndarray | None = None
        content_user: np.ndarray | None = None
        zq_user: np.ndarray | None = None
        if need_content or need_zq:
            item_content = _load_item_content_matrix(cfg.sasrec_content_run)
            item_content_norm = _row_normalize(item_content)
            if need_content:
                content_user = _load_user_vec_artifact(cfg.sasrec_content_run, all_uids)
                if cfg.permute_features:
                    content_user = _apply_uid_stable_permutation(content_user, permute_seed)
            if need_zq:
                if cfg.permute_features:
                    perm_codes = _apply_uid_stable_permutation(user_codes_rqvae, permute_seed)
                    zq_user = _reconstruct_zq_from_rqvae(perm_codes, cfg.rqvae_run)
                else:
                    zq_user = _reconstruct_zq_from_rqvae(user_codes_rqvae, cfg.rqvae_run)
        self._item_content = item_content
        self._item_content_norm = item_content_norm
        self._content_user = content_user
        self._zq_user = zq_user
        self._content_user_norm = (
            np.linalg.norm(content_user, axis=1).astype(np.float32) if content_user is not None else None
        )
        self._zq_user_norm = (
            np.linalg.norm(zq_user, axis=1).astype(np.float32) if zq_user is not None else None
        )
        self._item_content_norms = (
            np.linalg.norm(item_content, axis=1).astype(np.float32) if item_content is not None else None
        )

        sasrec_id_user: np.ndarray | None = None
        sasrec_id_item: np.ndarray | None = None
        sasrec_provider: SasrecScoreProvider | None = None
        if "sasrec_score" in self.active_features:
            if cfg.sasrec_id_run is None:
                raise ValueError(
                    "InteractionConfig.sasrec_id_run is required when "
                    "'sasrec_score' is in active_features (Block D D1)."
                )
            if cfg.sasrec_score_state_source == "split_aware":
                sasrec_provider = SasrecScoreProvider(
                    run_name=cfg.sasrec_id_run,
                    all_uids=all_uids,
                    item_id_map=item_id_map,
                    permute_seed=permute_seed if cfg.permute_features else None,
                )
                sasrec_id_item = sasrec_provider.item_matrix
            elif cfg.sasrec_score_state_source == "legacy_first_available":
                sasrec_id_user = _load_user_vec_artifact(cfg.sasrec_id_run, all_uids)
                sasrec_id_item = _load_sasrec_id_item_matrix(cfg.sasrec_id_run, item_id_map)
                if cfg.permute_features:
                    sasrec_id_user = _apply_uid_stable_permutation(
                        sasrec_id_user, permute_seed
                    )
            else:
                raise ValueError(
                    "InteractionConfig.sasrec_score_state_source must be "
                    "'split_aware' or 'legacy_first_available', got "
                    f"{cfg.sasrec_score_state_source!r}"
                )
        self._sasrec_id_user = sasrec_id_user
        self._sasrec_id_item = sasrec_id_item
        self._sasrec_provider = sasrec_provider

        codemf_user_vec: np.ndarray | None = None
        codemf_item_matrix: np.ndarray | None = None
        if "codemf_score" in self.active_features:
            item_w, tables = _load_codemf_matrices(cfg.codemf_run)
            assert item_w.shape[0] == self.n_items + 1
            codemf_item_matrix = item_w[1:]
            D = len(tables)
            assert user_codes_rqvae.shape[1] == D, (
                f"CodeMF expects D={D} (matches RQ-VAE D), got codes with shape "
                f"{user_codes_rqvae.shape}"
            )
            codes = user_codes_rqvae
            if cfg.permute_features:
                codes = _apply_uid_stable_permutation(codes, permute_seed)
            codemf_user_vec = np.zeros((self.n_users, codemf_item_matrix.shape[1]), dtype=np.float32)
            for d in range(D):
                codemf_user_vec += tables[d][codes[:, d]]
        self._codemf_user_vec = codemf_user_vec
        self._codemf_item_matrix = codemf_item_matrix

        need_p2 = any(f.startswith("hsk_prefix2") for f in self.active_features)
        need_p3 = any(f.startswith("hsk_prefix3") for f in self.active_features)
        self._user_group_p2: np.ndarray | None = None
        self._user_group_p3: np.ndarray | None = None
        self._p2_count = self._p2_distinct = self._p2_rank = None
        self._p3_count = self._p3_distinct = self._p3_rank = None
        self._user_listens_count: sp.csr_matrix | None = None
        self._user_listens_distinct: sp.csr_matrix | None = None

        compat_features_active = any(
            f.startswith("compat_") for f in self.active_features
        )
        if need_p2 or need_p3 or compat_features_active:
            extra_parquets: list[Path] | None = None
            if cfg.use_a2_listens:
                if val_parquet is None:
                    raise ValueError(
                        "InteractionConfig.use_a2_listens=True requires "
                        "val_parquet to be passed to InteractionFeatureBuilder."
                    )
                extra_parquets = [val_parquet]
            self._user_listens_count, self._user_listens_distinct = _build_user_listens(
                train_parquet=train_parquet,
                item_id_map=item_id_map,
                all_uids=all_uids,
                extra_parquets=extra_parquets,
            )
            hsk_codes = user_codes_hsk
            if cfg.permute_features:
                hsk_codes = _apply_uid_stable_permutation(hsk_codes, permute_seed)
            if need_p2 or need_p3:
                assert hsk_codes.shape[1] >= 3, (
                    f"HSK codes must have at least 3 levels for prefix2/prefix3 "
                    f"features, got {hsk_codes.shape}"
                )

            if need_p2:
                pair = hsk_codes[:, 0].astype(np.int64) * (int(hsk_codes[:, 1].max()) + 1) + hsk_codes[:, 1].astype(np.int64)
                uniq, inv = np.unique(pair, return_inverse=True)
                self._user_group_p2 = inv.astype(np.int64)
                logger.info("HSK prefix2 groups: %d unique", uniq.size)
                cnt, dist, rk = _build_prefix_popularity(
                    train_parquet=train_parquet,
                    item_id_map=item_id_map,
                    all_uids=all_uids,
                    user_groups=self._user_group_p2,
                    n_groups=int(uniq.size),
                    extra_parquets=extra_parquets,
                )
                self._p2_count = cnt
                self._p2_distinct = dist
                self._p2_rank = rk

            if need_p3:
                self._user_group_p3 = hsk_codes[:, 2].astype(np.int64)
                n3 = int(self._user_group_p3.max()) + 1
                logger.info("HSK prefix3 groups: %d unique", n3)
                cnt, dist, rk = _build_prefix_popularity(
                    train_parquet=train_parquet,
                    item_id_map=item_id_map,
                    all_uids=all_uids,
                    user_groups=self._user_group_p3,
                    n_groups=n3,
                    extra_parquets=extra_parquets,
                )
                self._p3_count = cnt
                self._p3_distinct = dist
                self._p3_rank = rk

        compat_features = [f for f in self.active_features if f.startswith("compat_")]
        self._compat_packs: dict[tuple[int, int], _CompatPack] = {}
        if compat_features:
            assert cfg.compat_run is not None, (
                "InteractionConfig.compat_run must be set when compat_* features are active"
            )
            compat_dir = REPO_ROOT / "artifacts" / "compatibility" / cfg.compat_run
            assert compat_dir.exists(), f"compat_run dir not found: {compat_dir}"
            compat_user_codes = (
                _apply_uid_stable_permutation(user_codes_hsk, permute_seed)
                if cfg.permute_features
                else user_codes_hsk
            )
            assert self._user_listens_count is not None, (
                "compat features require _user_listens_count for LOO; ensure "
                "compat_features_active branch in __init__ is reached"
            )
            seen_pairs: set[tuple[int, int]] = set()
            for f in compat_features:
                du, di = _parse_compat_feature_name(f)
                if (du, di) in seen_pairs:
                    continue
                seen_pairs.add((du, di))
                npz_path = compat_dir / f"compat_u{du}_i{di}.npz"
                assert npz_path.exists(), f"compat npz not found: {npz_path}"
                z = np.load(npz_path)
                compat = z["compat"].astype(np.float32)
                count_gh = z["count_gh"].astype(np.float64)
                count_g = z["count_g"].astype(np.float64)
                count_h = z["count_h"].astype(np.float64)
                n_total = float(np.asarray(z["n_total"]).reshape(-1)[0])
                alpha = float(np.asarray(z["alpha"]).reshape(-1)[0])
                user_group_keys = z["user_group_keys"]
                item_group_idx_real = z["item_group_idx"].astype(np.int64)
                assert item_group_idx_real.shape[0] == self.n_items, (
                    f"compat ({du},{di}) item_group_idx length {item_group_idx_real.shape[0]} "
                    f"!= n_items {self.n_items}"
                )
                prefix_to_g: dict[tuple[int, ...], int] = {
                    tuple(int(c) for c in row): i
                    for i, row in enumerate(user_group_keys)
                }
                user_group_per_row = np.full(self.n_users, -1, dtype=np.int64)
                real_user_group_per_row = np.full(self.n_users, -1, dtype=np.int64)
                for u_row in range(self.n_users):
                    lookup_key = tuple(int(c) for c in compat_user_codes[u_row, :du])
                    real_key = tuple(int(c) for c in user_codes_hsk[u_row, :du])
                    user_group_per_row[u_row] = prefix_to_g.get(lookup_key, -1)
                    real_user_group_per_row[u_row] = prefix_to_g.get(real_key, -1)
                n_resolved = int((user_group_per_row >= 0).sum())
                if n_resolved < self.n_users:
                    logger.info(
                        "compat (%d, %d): %d / %d users have prefix in train; "
                        "rest fall back to compat=0",
                        du, di, n_resolved, self.n_users,
                    )
                S_item_real = sp.csr_matrix(
                    (
                        np.ones(self.n_items, dtype=np.float64),
                        (
                            np.arange(self.n_items, dtype=np.int64),
                            item_group_idx_real,
                        ),
                    ),
                    shape=(self.n_items, int(count_h.shape[0])),
                )
                user_listens_per_item_group = np.asarray(
                    (self._user_listens_count.astype(np.float64) @ S_item_real).todense(),
                    dtype=np.float64,
                )
                item_group_idx = item_group_idx_real
                if cfg.compat_permute_user:
                    perm = np.random.default_rng(int(permute_seed) + 991 * du).permutation(
                        self.n_users
                    )
                    user_group_per_row = user_group_per_row[perm]
                elif cfg.compat_random_hash_user:
                    n_user_groups = int(compat.shape[0])
                    user_group_per_row = np.random.default_rng(
                        int(permute_seed) + 1979 * du
                    ).integers(0, n_user_groups, size=self.n_users, dtype=np.int64)
                if cfg.compat_permute_item:
                    perm = np.random.default_rng(int(permute_seed) + 1297 * di).permutation(
                        self.n_items
                    )
                    item_group_idx = item_group_idx[perm]
                elif cfg.compat_random_hash_item:
                    n_item_groups = int(compat.shape[1])
                    item_group_idx = np.random.default_rng(
                        int(permute_seed) + 1721 * di
                    ).integers(0, n_item_groups, size=self.n_items, dtype=np.int64)
                self._compat_packs[(du, di)] = _CompatPack(
                    compat=compat,
                    user_group_per_row=user_group_per_row,
                    real_user_group_per_row=real_user_group_per_row,
                    item_group_per_item=item_group_idx,
                    count_gh=count_gh,
                    count_g=count_g,
                    count_h=count_h,
                    n_total=n_total,
                    alpha=alpha,
                    user_listens_per_item_group=user_listens_per_item_group,
                )
                logger.info(
                    "compat (%d, %d): n_user_groups=%d n_item_groups=%d "
                    "compat range [%.3f, %.3f] LOO-listens-mean=%.2f",
                    du, di,
                    int(compat.shape[0]),
                    int(compat.shape[1]),
                    float(compat.min()),
                    float(compat.max()),
                    float(user_listens_per_item_group.mean()),
                )

        prefix_features_active = any(
            f.startswith("prefix_user_") or f.startswith("prefix_item_")
            for f in self.active_features
        )
        self._prefix_user_codes_encoded: np.ndarray | None = None
        self._prefix_item_codes_encoded: np.ndarray | None = None
        self._prefix_vocab_user_sizes: tuple[int, ...] | None = None
        self._prefix_vocab_item_sizes: tuple[int, ...] | None = None
        if prefix_features_active:
            assert cfg.prefix_vocab_run is not None, (
                "prefix_user_* / prefix_item_* features require "
                "InteractionConfig.prefix_vocab_run to be set"
            )
            from src.semantic_ids.prefix_tokens import (  # noqa: WPS433
                encode_prefix,
                load_vocab,
            )
            vocab_dir = REPO_ROOT / "artifacts" / "prefix_vocab" / cfg.prefix_vocab_run
            user_vocab_path = vocab_dir / "user_vocab.json"
            item_vocab_path = vocab_dir / "item_vocab.json"
            assert user_vocab_path.exists(), f"missing {user_vocab_path}"
            assert item_vocab_path.exists(), f"missing {item_vocab_path}"
            user_vocab = load_vocab(user_vocab_path)
            item_vocab = load_vocab(item_vocab_path)
            assert user_vocab.depth == user_codes_hsk.shape[1], (
                f"user vocab depth {user_vocab.depth} != "
                f"user codes depth {user_codes_hsk.shape[1]}"
            )
            self._prefix_vocab_user_sizes = user_vocab.sizes
            self._prefix_vocab_item_sizes = item_vocab.sizes
            user_codes_for_prefix = (
                _apply_uid_stable_permutation(user_codes_hsk, permute_seed)
                if cfg.permute_features
                else user_codes_hsk
            )
            user_encoded, user_oov = encode_prefix(user_codes_for_prefix, user_vocab)
            assert cfg.item_codes_run is not None, (
                "prefix_item_* features require InteractionConfig.item_codes_run"
            )
            item_codes_path = (
                REPO_ROOT / "artifacts" / "item_codes" / cfg.item_codes_run / "item_codes.npy"
            )
            assert item_codes_path.exists(), f"missing {item_codes_path}"
            item_codes_raw = np.load(item_codes_path)
            assert item_codes_raw.shape[0] == self.n_items, (
                f"item codes rows {item_codes_raw.shape[0]} != n_items {self.n_items}"
            )
            item_encoded, item_oov = encode_prefix(item_codes_raw, item_vocab)
            self._prefix_user_codes_encoded = user_encoded.astype(np.int64)
            self._prefix_item_codes_encoded = item_encoded.astype(np.int64)
            logger.info(
                "prefix vocab loaded: user sizes=%s, item sizes=%s",
                user_vocab.sizes,
                item_vocab.sizes,
            )
            user_oov_rate = float(user_oov.any(axis=1).mean())
            item_oov_rate = float(item_oov.any(axis=1).mean())
            logger.info(
                "prefix encoding OOV rates: user any-level=%.4f, item any-level=%.4f",
                user_oov_rate,
                item_oov_rate,
            )


    @property
    def feature_names(self) -> list[str]:
        return [f"x_{name}" for name in self.active_features]

    def compute_for_pairs(
        self,
        user_rows: np.ndarray,
        item_dense_ids: np.ndarray,
        *,
        split: Literal["train", "val", "test"] | None = None,
    ) -> np.ndarray:
        """Per-element feature computation for every ``(u_row, i)`` row."""
        u = np.asarray(user_rows, dtype=np.int64)
        i = np.asarray(item_dense_ids, dtype=np.int64)
        N = u.shape[0]
        if N == 0:
            return np.zeros((0, len(self.active_features)), dtype=np.float32)

        self._check_split_required(split)
        cols: list[np.ndarray] = []
        for name in self.active_features:
            cols.append(self._row_feature(name, u, i, split=split))
        return np.stack(cols, axis=1).astype(np.float32)

    def compute_for_user_block(
        self,
        user_rows: np.ndarray,
        *,
        split: Literal["train", "val", "test"] | None = None,
    ) -> np.ndarray:
        """Compute all ``n_items`` scores at once for a user block."""
        u = np.asarray(user_rows, dtype=np.int64)
        B = u.shape[0]
        self._check_split_required(split)
        out = np.zeros((B, self.n_items, len(self.active_features)), dtype=np.float32)
        for k, name in enumerate(self.active_features):
            out[:, :, k] = self._block_feature(name, u, split=split)
        return out

    def _check_split_required(
        self, split: Literal["train", "val", "test"] | None
    ) -> None:
        if (
            self._sasrec_provider is not None
            and "sasrec_score" in self.active_features
            and split is None
        ):
            raise RuntimeError(
                "InteractionFeatureBuilder: 'split' kwarg is required when "
                "the split-aware SasrecScoreProvider is active (set "
                "InteractionConfig.sasrec_score_state_source='legacy_first_available' "
                "to disable)."
            )


    def _row_feature(
        self,
        name: str,
        u: np.ndarray,
        i: np.ndarray,
        *,
        split: Literal["train", "val", "test"] | None = None,
    ) -> np.ndarray:
        if name == "audio_dot":
            assert self._audio_user is not None and self._item_audio is not None
            return (self._audio_user[u] * self._item_audio[i]).sum(axis=1).astype(np.float32)
        if name == "content_dot":
            assert self._content_user is not None and self._item_content is not None
            return (self._content_user[u] * self._item_content[i]).sum(axis=1).astype(np.float32)
        if name == "content_cos":
            assert (
                self._content_user is not None
                and self._item_content is not None
                and self._content_user_norm is not None
                and self._item_content_norms is not None
            )
            num = (self._content_user[u] * self._item_content[i]).sum(axis=1)
            den = self._content_user_norm[u] * self._item_content_norms[i] + 1e-8
            return (num / den).astype(np.float32)
        if name == "zq_dot":
            assert self._zq_user is not None and self._item_content is not None
            return (self._zq_user[u] * self._item_content[i]).sum(axis=1).astype(np.float32)
        if name == "zq_cos":
            assert (
                self._zq_user is not None
                and self._item_content is not None
                and self._zq_user_norm is not None
                and self._item_content_norms is not None
            )
            num = (self._zq_user[u] * self._item_content[i]).sum(axis=1)
            den = self._zq_user_norm[u] * self._item_content_norms[i] + 1e-8
            return (num / den).astype(np.float32)
        if name == "codemf_score":
            assert self._codemf_user_vec is not None and self._codemf_item_matrix is not None
            return (
                self._codemf_user_vec[u] * self._codemf_item_matrix[i]
            ).sum(axis=1).astype(np.float32)
        if name == "sasrec_score":
            if self._sasrec_provider is not None:
                assert split is not None
                return self._sasrec_provider.score(split, u, i)
            assert (
                self._sasrec_id_user is not None
                and self._sasrec_id_item is not None
            )
            return (
                self._sasrec_id_user[u] * self._sasrec_id_item[i]
            ).sum(axis=1).astype(np.float32)
        if name == "hsk_prefix2_count":
            grp = self._sparse_lookup_rows(self._p2_count, self._user_group_p2[u], i)
            self_v = self._sparse_lookup_rows(self._user_listens_count, u, i)
            return np.maximum(grp - self_v, 0.0).astype(np.float32)
        if name == "hsk_prefix2_distinct":
            grp = self._sparse_lookup_rows(self._p2_distinct, self._user_group_p2[u], i)
            self_v = self._sparse_lookup_rows(self._user_listens_distinct, u, i)
            return np.maximum(grp - self_v, 0.0).astype(np.float32)
        if name == "hsk_prefix2_rank_inv":
            return self._loo_rank_inv_pair(
                distinct_mat=self._p2_distinct,
                user_groups=self._user_group_p2,
                u=u, i=i,
            )
        if name == "hsk_prefix3_count":
            grp = self._sparse_lookup_rows(self._p3_count, self._user_group_p3[u], i)
            self_v = self._sparse_lookup_rows(self._user_listens_count, u, i)
            return np.maximum(grp - self_v, 0.0).astype(np.float32)
        if name == "hsk_prefix3_distinct":
            grp = self._sparse_lookup_rows(self._p3_distinct, self._user_group_p3[u], i)
            self_v = self._sparse_lookup_rows(self._user_listens_distinct, u, i)
            return np.maximum(grp - self_v, 0.0).astype(np.float32)
        if name == "hsk_prefix3_rank_inv":
            return self._loo_rank_inv_pair(
                distinct_mat=self._p3_distinct,
                user_groups=self._user_group_p3,
                u=u, i=i,
            )
        if name.startswith("compat_"):
            du, di = _parse_compat_feature_name(name)
            pack = self._compat_packs[(du, di)]
            g = pack.user_group_per_row[u]
            h = pack.item_group_per_item[i]
            valid = g >= 0
            out = np.zeros(u.shape[0], dtype=np.float32)
            if valid.any():
                u_valid = u[valid]
                h_valid = h[valid]
                unique_u, inv = np.unique(u_valid, return_inverse=True)
                listens_block = loo_safe_user_listens(
                    lookup_g=pack.user_group_per_row[unique_u],
                    real_g=pack.real_user_group_per_row[unique_u],
                    user_listens_block=pack.user_listens_per_item_group[unique_u],
                )
                loo_rows = smoothed_loo_lift_block(
                    g_block=pack.user_group_per_row[unique_u],
                    count_gh=pack.count_gh,
                    count_g=pack.count_g,
                    count_h=pack.count_h,
                    n_total=pack.n_total,
                    alpha=pack.alpha,
                    user_listens_block=listens_block,
                )
                pair_scores = loo_rows[inv, h_valid]
                out[valid] = pair_scores.astype(np.float32)
            return out
        if name.startswith("prefix_user_L"):
            level = int(name[len("prefix_user_L"):])
            assert self._prefix_user_codes_encoded is not None
            return self._prefix_user_codes_encoded[u, level - 1].astype(np.float32)
        if name.startswith("prefix_item_L"):
            level = int(name[len("prefix_item_L"):])
            assert self._prefix_item_codes_encoded is not None
            return self._prefix_item_codes_encoded[i, level - 1].astype(np.float32)
        raise ValueError(f"Unhandled feature {name!r}")

    def _loo_rank_inv_pair(
        self,
        distinct_mat: sp.csr_matrix,
        user_groups: np.ndarray,
        u: np.ndarray,
        i: np.ndarray,
    ) -> np.ndarray:
        """Per-pair rank_inv with leave-one-user-out."""
        assert self._user_listens_distinct is not None
        out = np.zeros(u.shape[0], dtype=np.float32)
        cache: dict[int, dict[int, float]] = {}
        for uu in np.unique(u).tolist():
            uu = int(uu)
            g = int(user_groups[uu])
            row_start = distinct_mat.indptr[g]
            row_end = distinct_mat.indptr[g + 1]
            cols = distinct_mat.indices[row_start:row_end].copy()
            vals = distinct_mat.data[row_start:row_end].astype(np.float32).copy()
            u_start = self._user_listens_distinct.indptr[uu]
            u_end = self._user_listens_distinct.indptr[uu + 1]
            u_cols = self._user_listens_distinct.indices[u_start:u_end]
            if u_cols.size > 0 and cols.size > 0:
                pos = np.searchsorted(cols, u_cols)
                valid = (pos < cols.size) & (cols[np.minimum(pos, cols.size - 1)] == u_cols)
                vals[pos[valid]] -= 1.0
            keep = vals > 0
            cols = cols[keep]
            vals = vals[keep]
            if cols.size > 0:
                order_g = np.lexsort((cols, -vals))
                ranks = np.empty(cols.size, dtype=np.float32)
                ranks[order_g] = np.arange(1, cols.size + 1, dtype=np.float32)
                rank_inv = 1.0 / (ranks + 1.0)
                cache[uu] = {int(c): float(r) for c, r in zip(cols.tolist(), rank_inv.tolist(), strict=True)}
            else:
                cache[uu] = {}
        for uu, mapping in cache.items():
            mask = u == uu
            if not mask.any():
                continue
            cols_query = i[mask]
            out[mask] = np.fromiter(
                (mapping.get(int(c), 0.0) for c in cols_query.tolist()),
                dtype=np.float32, count=cols_query.size,
            )
        return out

    def _block_feature(
        self,
        name: str,
        u: np.ndarray,
        *,
        split: Literal["train", "val", "test"] | None = None,
    ) -> np.ndarray:
        """Compute the ``(B, n_items)`` feature score for a user block."""
        B = u.shape[0]
        if name == "audio_dot":
            assert self._audio_user is not None and self._item_audio is not None
            return self._audio_user[u] @ self._item_audio.T
        if name == "content_dot":
            assert self._content_user is not None and self._item_content is not None
            return self._content_user[u] @ self._item_content.T
        if name == "content_cos":
            assert (
                self._content_user is not None
                and self._item_content is not None
                and self._content_user_norm is not None
                and self._item_content_norms is not None
            )
            dots = self._content_user[u] @ self._item_content.T
            den = self._content_user_norm[u][:, None] * self._item_content_norms[None, :] + 1e-8
            return dots / den
        if name == "zq_dot":
            assert self._zq_user is not None and self._item_content is not None
            return self._zq_user[u] @ self._item_content.T
        if name == "zq_cos":
            assert (
                self._zq_user is not None
                and self._item_content is not None
                and self._zq_user_norm is not None
                and self._item_content_norms is not None
            )
            dots = self._zq_user[u] @ self._item_content.T
            den = self._zq_user_norm[u][:, None] * self._item_content_norms[None, :] + 1e-8
            return dots / den
        if name == "codemf_score":
            assert self._codemf_user_vec is not None and self._codemf_item_matrix is not None
            return self._codemf_user_vec[u] @ self._codemf_item_matrix.T
        if name == "sasrec_score":
            if self._sasrec_provider is not None:
                assert split is not None
                return self._sasrec_provider.score_full_catalog(split, u)
            assert (
                self._sasrec_id_user is not None
                and self._sasrec_id_item is not None
            )
            return self._sasrec_id_user[u] @ self._sasrec_id_item.T
        if name.startswith("hsk_prefix2"):
            return self._loo_hsk_block(name, u, depth=2)
        if name.startswith("hsk_prefix3"):
            return self._loo_hsk_block(name, u, depth=3)
        if name.startswith("compat_"):
            du, di = _parse_compat_feature_name(name)
            pack = self._compat_packs[(du, di)]
            g = pack.user_group_per_row[u]
            h = pack.item_group_per_item
            B = u.shape[0]
            out = np.zeros((B, self.n_items), dtype=np.float32)
            valid = g >= 0
            if valid.any():
                idx = np.where(valid)[0]
                u_valid = u[idx]
                listens_block = loo_safe_user_listens(
                    lookup_g=pack.user_group_per_row[u_valid],
                    real_g=pack.real_user_group_per_row[u_valid],
                    user_listens_block=pack.user_listens_per_item_group[u_valid],
                )
                loo_rows = smoothed_loo_lift_block(
                    g_block=pack.user_group_per_row[u_valid],
                    count_gh=pack.count_gh,
                    count_g=pack.count_g,
                    count_h=pack.count_h,
                    n_total=pack.n_total,
                    alpha=pack.alpha,
                    user_listens_block=listens_block,
                )
                out[idx] = loo_rows[:, h]
            return out
        if name.startswith("prefix_user_L"):
            level = int(name[len("prefix_user_L"):])
            assert self._prefix_user_codes_encoded is not None
            col = self._prefix_user_codes_encoded[u, level - 1].astype(np.float32)
            return np.broadcast_to(col[:, None], (u.shape[0], self.n_items)).copy()
        if name.startswith("prefix_item_L"):
            level = int(name[len("prefix_item_L"):])
            assert self._prefix_item_codes_encoded is not None
            row = self._prefix_item_codes_encoded[:, level - 1].astype(np.float32)
            return np.broadcast_to(row[None, :], (u.shape[0], self.n_items)).copy()
        raise ValueError(f"Unhandled feature {name!r}")

    def _loo_hsk_block(
        self, name: str, u: np.ndarray, depth: int
    ) -> np.ndarray:
        """Block (B, n_items) HSK feature with leave-one-user-out subtraction."""
        assert self._user_listens_count is not None
        assert self._user_listens_distinct is not None
        if depth == 2:
            count_mat = self._p2_count
            distinct_mat = self._p2_distinct
            user_groups = self._user_group_p2
        else:
            count_mat = self._p3_count
            distinct_mat = self._p3_distinct
            user_groups = self._user_group_p3
        groups = user_groups[u]
        block_count = np.asarray(count_mat[groups].todense(), dtype=np.float32)
        block_distinct = np.asarray(distinct_mat[groups].todense(), dtype=np.float32)
        user_count_block = np.asarray(self._user_listens_count[u].todense(), dtype=np.float32)
        user_distinct_block = np.asarray(self._user_listens_distinct[u].todense(), dtype=np.float32)
        loo_count = np.maximum(block_count - user_count_block, 0.0)
        loo_distinct = np.maximum(block_distinct - user_distinct_block, 0.0)
        if name.endswith("_count"):
            return loo_count
        if name.endswith("_distinct"):
            return loo_distinct
        if name.endswith("_rank_inv"):
            B, n_items = loo_distinct.shape
            out = np.zeros((B, n_items), dtype=np.float32)
            for b in range(B):
                row = loo_distinct[b]
                nz = np.nonzero(row > 0)[0]
                if nz.size == 0:
                    continue
                vals = row[nz]
                order_g = np.lexsort((nz, -vals))
                ranks = np.empty(nz.size, dtype=np.float32)
                ranks[order_g] = np.arange(1, nz.size + 1, dtype=np.float32)
                out[b, nz] = 1.0 / (ranks + 1.0)
            return out
        raise ValueError(f"Unhandled HSK block feature {name!r}")

    @staticmethod
    def _sparse_lookup_rows(
        mat: sp.csr_matrix, rows: np.ndarray, cols: np.ndarray
    ) -> np.ndarray:
        """Efficient per-pair lookup via CSR rows."""
        out = np.zeros(rows.shape[0], dtype=np.float32)
        order = np.argsort(rows, kind="stable")
        rows_sorted = rows[order]
        cols_sorted = cols[order]
        i = 0
        n = rows_sorted.size
        while i < n:
            j = i
            r = rows_sorted[i]
            while j < n and rows_sorted[j] == r:
                j += 1
            row_start = mat.indptr[r]
            row_end = mat.indptr[r + 1]
            row_cols = mat.indices[row_start:row_end]
            row_data = mat.data[row_start:row_end]
            ask = cols_sorted[i:j]
            pos = np.searchsorted(row_cols, ask)
            valid = (pos < row_cols.size) & (row_cols[np.minimum(pos, row_cols.size - 1)] == ask)
            vals = np.where(valid, row_data[np.minimum(pos, row_cols.size - 1)], 0.0)
            out[order[i:j]] = vals.astype(np.float32)
            i = j
        return out


def load_user_codes_for_all(
    codes_dir: Path, all_uids: np.ndarray
) -> np.ndarray:
    """Assemble the ``(n_users, D)`` code matrix in ``all_uids`` order."""
    splits = ("train", "val", "test")
    code_by_uid: dict[int, np.ndarray] = {}
    D: int | None = None
    for split in splits:
        codes_path = codes_dir / f"{split}_codes.npy"
        uids_path = codes_dir / f"{split}_user_ids.npy"
        if not (codes_path.exists() and uids_path.exists()):
            continue
        codes = np.load(codes_path).astype(np.int64)
        uids = np.load(uids_path).astype(np.int64)
        if D is None:
            D = int(codes.shape[1])
        for uid, code in zip(uids.tolist(), codes, strict=True):
            if int(uid) not in code_by_uid:
                code_by_uid[int(uid)] = code
    if D is None:
        raise RuntimeError(f"No code splits in {codes_dir}")
    out = np.zeros((len(all_uids), D), dtype=np.int64)
    for i, uid in enumerate(all_uids.tolist()):
        if int(uid) in code_by_uid:
            out[i] = code_by_uid[int(uid)]
        else:
            raise RuntimeError(f"uid {uid} missing in {codes_dir}")
    return out
