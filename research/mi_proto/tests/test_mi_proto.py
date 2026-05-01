"""Unit tests for MI-PROTO-RQ on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from research.mi_proto.model import MIProtoConfig, MIProtoQuantizer, l2_normalize
from research.mi_proto.extract import (
    build_user_interests,
    encode_users,
    primary_codes,
)
from research.mi_proto.trainer import fit_mi_proto


def _make_synthetic_world(
    n_items: int = 500,
    d: int = 16,
    n_clusters: int = 8,
    n_users: int = 40,
    seed: int = 42,
) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """Create items in `n_clusters` audio regions and users with 1-3 interests."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, d)).astype(np.float32)
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    item_cluster = rng.integers(0, n_clusters, size=n_items)
    item_emb = centers[item_cluster] + 0.1 * rng.normal(size=(n_items, d)).astype(np.float32)
    item_emb = item_emb / np.linalg.norm(item_emb, axis=1, keepdims=True)

    sequences: dict[int, np.ndarray] = {}
    user_ids = np.arange(1000, 1000 + n_users, dtype=np.int64)
    for u in user_ids:
        n_interests = int(rng.integers(1, 4))
        interests = rng.choice(n_clusters, size=n_interests, replace=False)
        items_u: list[int] = []
        for c in interests:
            pool = np.where(item_cluster == c)[0]
            size = int(rng.integers(5, min(20, len(pool)) + 1))
            items_u.extend(rng.choice(pool, size=size, replace=False).tolist())
        sequences[int(u)] = np.asarray(items_u, dtype=np.int64)
    return item_emb.astype(np.float32), sequences, user_ids


def test_prototypes_are_l2_comparable():
    item_emb, *_ = _make_synthetic_world()
    cfg = MIProtoConfig(G=8, K_int=3, D=2, K=16, seed=42)
    m = MIProtoQuantizer(cfg)
    m.fit_prototypes(item_emb)
    assert m.prototype_centroids is not None
    assert m.prototype_centroids.shape == (cfg.G, item_emb.shape[1])
    proto = m.assign_prototypes(item_emb)
    assert proto.shape == (len(item_emb),)
    assert proto.min() >= 0 and proto.max() < cfg.G
    assert len(np.unique(proto)) >= 4


def test_interest_extraction_respects_K_int_and_mass_sums_to_one():
    item_emb, sequences, uids = _make_synthetic_world()
    cfg = MIProtoConfig(G=8, K_int=3, D=2, K=16, seed=42)
    m = MIProtoQuantizer(cfg)
    m.fit_prototypes(item_emb)
    item_protos = m.assign_prototypes(item_emb)
    z_int, mass, proto_ids, valid = build_user_interests(m, sequences, uids, item_protos, item_emb)
    assert z_int.shape == (len(uids) * cfg.K_int, item_emb.shape[1])
    assert mass.shape == (len(uids), cfg.K_int)
    assert valid.shape == (len(uids), cfg.K_int)
    users_with_interests = valid.any(axis=1)
    assert users_with_interests.all(), "synthetic users all have history"
    assert (mass[:, 0] >= 1.0 / cfg.K_int - 1e-6).mean() > 0.9
    norms = np.linalg.norm(z_int[valid.reshape(-1)], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_rq_codes_are_in_range_and_reconstruct_reasonably():
    item_emb, sequences, uids = _make_synthetic_world()
    cfg = MIProtoConfig(G=8, K_int=3, D=3, K=16, seed=42)
    model, result = fit_mi_proto(
        cfg, item_emb=item_emb,
        item_used_in_train=np.arange(item_emb.shape[0]),
        train_sequences=sequences, train_user_ids=uids,
    )
    assert len(model.rq_codebooks) == cfg.D
    for cb in model.rq_codebooks:
        assert cb.shape == (cfg.K, item_emb.shape[1])
    assert 0.5 < result.mean_reconstruction_cosine <= 1.0 + 1e-6
    assert 0.0 < np.mean(result.level_occupancy) <= 1.0


def test_encode_decode_round_trip():
    item_emb, sequences, uids = _make_synthetic_world()
    cfg = MIProtoConfig(G=8, K_int=3, D=2, K=16, seed=42)
    model, _ = fit_mi_proto(
        cfg, item_emb=item_emb,
        item_used_in_train=np.arange(item_emb.shape[0]),
        train_sequences=sequences, train_user_ids=uids,
    )
    item_protos = getattr(model, "_item_prototypes")
    z_int, mass, proto_ids, valid = build_user_interests(model, sequences, uids, item_protos, item_emb)
    codes = encode_users(model, z_int, valid)
    assert codes.shape == (len(uids), cfg.K_int, cfg.D)
    for n in range(len(uids)):
        for k in range(cfg.K_int):
            if valid[n, k]:
                assert codes[n, k].min() >= 0 and codes[n, k].max() < cfg.K
            else:
                assert (codes[n, k] == -1).all()
    prim = primary_codes(codes, mass)
    assert prim.shape == (len(uids), cfg.D)


def test_save_load_roundtrip(tmp_path):
    item_emb, sequences, uids = _make_synthetic_world()
    cfg = MIProtoConfig(G=8, K_int=3, D=2, K=16, seed=42)
    model, _ = fit_mi_proto(
        cfg, item_emb=item_emb,
        item_used_in_train=np.arange(item_emb.shape[0]),
        train_sequences=sequences, train_user_ids=uids,
    )
    path = tmp_path / "m.npz"
    model.save(path)
    loaded = MIProtoQuantizer.load(path)
    assert loaded.cfg == model.cfg
    np.testing.assert_allclose(loaded.prototype_centroids, model.prototype_centroids)
    for a, b in zip(loaded.rq_codebooks, model.rq_codebooks, strict=True):
        np.testing.assert_allclose(a, b)


def test_determinism_same_seed():
    item_emb, sequences, uids = _make_synthetic_world()
    cfg = MIProtoConfig(G=8, K_int=3, D=2, K=16, seed=42)
    m1, _ = fit_mi_proto(cfg, item_emb=item_emb, item_used_in_train=np.arange(item_emb.shape[0]),
                         train_sequences=sequences, train_user_ids=uids)
    m2, _ = fit_mi_proto(cfg, item_emb=item_emb, item_used_in_train=np.arange(item_emb.shape[0]),
                         train_sequences=sequences, train_user_ids=uids)
    np.testing.assert_allclose(m1.prototype_centroids, m2.prototype_centroids)
    for a, b in zip(m1.rq_codebooks, m2.rq_codebooks, strict=True):
        np.testing.assert_allclose(a, b)


def test_interest_tie_break_is_prototype_id_asc():
    """Two prototypes with equal mass -> lower id wins."""
    item_emb = np.eye(4, dtype=np.float32)
    sequences = {1000: np.array([0, 1], dtype=np.int64)}
    user_ids = np.array([1000], dtype=np.int64)
    cfg = MIProtoConfig(G=4, K_int=2, D=1, K=4, seed=0)
    m = MIProtoQuantizer(cfg)
    m.fit_prototypes(item_emb)
    proto = m.assign_prototypes(item_emb)
    z_int, mass, proto_ids, valid = build_user_interests(m, sequences, user_ids, proto, item_emb)
    assert proto_ids[0, 0] != proto_ids[0, 1]
    chosen = set(int(x) for x in proto_ids[0])
    expected = {int(proto[0]), int(proto[1])}
    assert chosen == expected
