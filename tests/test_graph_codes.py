from __future__ import annotations

import json
import tempfile
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from src.semantic_ids.graph_codes import (
    GraphCodesArtifacts,
    ItemGraphCodesArtifacts,
    Node2VecConfig,
    RecursiveLouvainConfig,
    biased_random_walks,
    build_bipartite_graph,
    build_item_graph_codes_louvain,
    build_item_graph_codes_n2v,
    build_user_graph_codes_louvain,
    build_user_graph_codes_n2v,
    collect_node_codes,
    collect_node_vectors,
    default_graph_run_name,
    recursive_louvain,
    save_item_graph_codes,
    save_user_graph_codes,
    train_skipgram,
)




def _toy_train_sequences(n_users: int = 8, n_items: int = 12, seed: int = 0) -> dict:
    """Build a small but non-trivial bipartite interaction set."""
    rng = np.random.default_rng(seed)
    sequences = {}
    for uid in range(n_users):
        if uid < n_users // 2:
            choice_pool = list(range(n_items // 2))
        else:
            choice_pool = list(range(n_items // 2, n_items))
        n_listens = rng.integers(low=8, high=20)
        items = rng.choice(choice_pool, size=int(n_listens), replace=True)
        sequences[uid] = items.astype(np.int64)
    return sequences




def test_build_bipartite_graph_node_kinds_and_edges():
    seqs = _toy_train_sequences(n_users=4, n_items=6)
    G = build_bipartite_graph(seqs, n_items=6)
    user_nodes = [n for n in G.nodes if n[0] == "u"]
    item_nodes = [n for n in G.nodes if n[0] == "i"]
    assert len(user_nodes) == 4
    assert len(item_nodes) > 0
    for u, v in G.edges:
        assert {u[0], v[0]} == {"u", "i"}, f"non-bipartite edge {u}-{v}"


def test_build_bipartite_graph_weights_are_listen_counts():
    seqs = {0: np.array([1, 1, 1, 2], dtype=np.int64), 1: np.array([2, 3], dtype=np.int64)}
    G = build_bipartite_graph(seqs, n_items=4, weight_mode="count")
    assert G[("u", 0)][("i", 1)]["weight"] == 3.0
    assert G[("u", 0)][("i", 2)]["weight"] == 1.0
    assert G[("u", 1)][("i", 2)]["weight"] == 1.0
    assert G[("u", 1)][("i", 3)]["weight"] == 1.0


def test_build_bipartite_graph_binary_mode():
    seqs = {0: np.array([1, 1, 1], dtype=np.int64)}
    G = build_bipartite_graph(seqs, n_items=4, weight_mode="binary")
    assert G[("u", 0)][("i", 1)]["weight"] == 1.0


def test_build_bipartite_graph_invalid_weight_mode():
    with pytest.raises(ValueError):
        build_bipartite_graph({0: np.array([0])}, n_items=2, weight_mode="bogus")




def test_biased_random_walks_count_and_length():
    G = build_bipartite_graph(_toy_train_sequences(n_users=6, n_items=8), n_items=8)
    walks = biased_random_walks(
        G, n_walks_per_node=2, walk_length=10, p_return=1.0, q_inout=1.0, seed=0
    )
    expected = 2 * G.number_of_nodes()
    assert len(walks) == expected
    assert all(len(w) <= 10 for w in walks)
    assert all(len(w) >= 1 for w in walks)
    for w in walks:
        assert w[0] in G.nodes


def test_biased_random_walks_seed_determinism():
    G = build_bipartite_graph(_toy_train_sequences(n_users=4, n_items=6), n_items=6)
    w1 = biased_random_walks(G, n_walks_per_node=2, walk_length=8, p_return=1.0, q_inout=1.0, seed=42)
    w2 = biased_random_walks(G, n_walks_per_node=2, walk_length=8, p_return=1.0, q_inout=1.0, seed=42)
    assert len(w1) == len(w2)
    for a, b in zip(w1, w2, strict=True):
        assert a == b


def test_biased_random_walks_different_seeds_differ():
    G = build_bipartite_graph(_toy_train_sequences(n_users=4, n_items=6), n_items=6)
    w1 = biased_random_walks(G, n_walks_per_node=2, walk_length=8, p_return=1.0, q_inout=1.0, seed=42)
    w2 = biased_random_walks(G, n_walks_per_node=2, walk_length=8, p_return=1.0, q_inout=1.0, seed=43)
    assert any(a != b for a, b in zip(w1, w2, strict=False))




def test_train_skipgram_produces_dim_correct_embeddings():
    G = build_bipartite_graph(_toy_train_sequences(n_users=4, n_items=6), n_items=6)
    walks = biased_random_walks(G, n_walks_per_node=3, walk_length=8, p_return=1.0, q_inout=1.0, seed=0)
    cfg = Node2VecConfig(
        dim=16, walk_length=8, n_walks_per_node=3, n_epochs=1,
        n_negatives=2, batch_size=64, learning_rate=0.01, seed=0, device="cpu",
    )
    embs = train_skipgram(walks, cfg=cfg)
    for n in G.nodes:
        if n in embs:
            assert embs[n].shape == (16,)
            assert embs[n].dtype == np.float32




def test_recursive_louvain_depth_invariant():
    G = build_bipartite_graph(_toy_train_sequences(n_users=8, n_items=12), n_items=12)
    cfg = RecursiveLouvainConfig(depth=3, resolution=1.0, min_cluster_size=2, seed=0)
    res = recursive_louvain(G, cfg=cfg)
    for n, codes in res.node_codes.items():
        assert len(codes) == 3
        assert all(isinstance(c, int) for c in codes)
    assert len(res.modularity_per_level) == 3


def test_recursive_louvain_separates_two_clusters():
    """Two well-separated cliques must end up in different level-1 communities."""
    G = nx.Graph()
    G.add_edge(("u", 0), ("i", 0), weight=5.0)
    G.add_edge(("u", 0), ("i", 1), weight=5.0)
    G.add_edge(("u", 1), ("i", 0), weight=5.0)
    G.add_edge(("u", 1), ("i", 1), weight=5.0)
    G.add_edge(("u", 2), ("i", 2), weight=5.0)
    G.add_edge(("u", 2), ("i", 3), weight=5.0)
    G.add_edge(("u", 3), ("i", 2), weight=5.0)
    G.add_edge(("u", 3), ("i", 3), weight=5.0)
    cfg = RecursiveLouvainConfig(depth=2, resolution=1.0, min_cluster_size=2, seed=0)
    res = recursive_louvain(G, cfg=cfg)
    c0 = res.node_codes[("u", 0)][0]
    c2 = res.node_codes[("u", 2)][0]
    assert c0 != c2


def test_recursive_louvain_invalid_depth():
    G = build_bipartite_graph(_toy_train_sequences(n_users=2, n_items=4), n_items=4)
    with pytest.raises(ValueError):
        recursive_louvain(G, cfg=RecursiveLouvainConfig(depth=0))




def test_collect_node_vectors_cold_start_zeroed():
    embs = {("u", 0): np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    ids = np.array([0, 1], dtype=np.int64)
    vecs, miss = collect_node_vectors(embs, ids, kind="u", dim=3)
    assert vecs.shape == (2, 3)
    np.testing.assert_array_equal(vecs[0], np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(vecs[1], np.zeros(3, dtype=np.float32))
    assert miss[0] == False  # noqa: E712
    assert miss[1] == True   # noqa: E712


def test_collect_node_codes_cold_start_zeroed():
    codes_dict = {("u", 0): np.array([3, 5, 7], dtype=np.int64)}
    ids = np.array([0, 1], dtype=np.int64)
    codes, miss = collect_node_codes(codes_dict, ids, kind="u", depth=3)
    assert codes.shape == (2, 3)
    np.testing.assert_array_equal(codes[0], np.array([3, 5, 7], dtype=np.int64))
    np.testing.assert_array_equal(codes[1], np.zeros(3, dtype=np.int64))




def test_build_user_graph_codes_n2v_shape_and_dtype():
    seqs = _toy_train_sequences(n_users=8, n_items=12)
    train_uids = np.array(list(seqs.keys()), dtype=np.int64)
    val_uids = np.array([0, 1, 99], dtype=np.int64)
    cfg = Node2VecConfig(
        dim=16, walk_length=6, n_walks_per_node=2, n_epochs=1,
        n_negatives=2, batch_size=64, learning_rate=0.01, seed=0, device="cpu",
    )
    art = build_user_graph_codes_n2v(
        seqs,
        train_user_ids=train_uids,
        val_user_ids=val_uids,
        test_user_ids=None,
        n_items=12,
        branching=(2, 2, 2),
        min_cluster_size=1,
        n2v_cfg=cfg,
        seed=0,
    )
    assert art.train_codes.shape == (8, 3)
    assert art.train_codes.dtype == np.int64
    assert art.val_codes.shape == (3, 3)
    assert art.val_codes.dtype == np.int64
    assert art.test_codes is None
    assert art.metadata["method"] == "n2v_then_hsk"
    assert art.metadata["D"] == 3
    assert art.metadata["cold_start_val"] == 1


def test_build_item_graph_codes_n2v_shape():
    seqs = _toy_train_sequences(n_users=6, n_items=10)
    cfg = Node2VecConfig(
        dim=16, walk_length=6, n_walks_per_node=2, n_epochs=1,
        n_negatives=2, batch_size=64, learning_rate=0.01, seed=0, device="cpu",
    )
    art = build_item_graph_codes_n2v(
        seqs, n_items=10, branching=(2, 2, 2), min_cluster_size=1, n2v_cfg=cfg, seed=0,
        save_embeddings=True,
    )
    assert art.item_codes.shape == (10, 3)
    assert art.item_codes.dtype == np.int64
    assert art.item_ids.shape == (10,)
    assert art.item_embeddings is not None
    assert art.item_embeddings.shape == (10, 16)




def test_build_user_graph_codes_louvain_shape_and_dtype():
    seqs = _toy_train_sequences(n_users=8, n_items=12)
    train_uids = np.array(list(seqs.keys()), dtype=np.int64)
    test_uids = np.array([0, 1, 999], dtype=np.int64)
    cfg = RecursiveLouvainConfig(depth=3, resolution=1.0, min_cluster_size=1, seed=0)
    art = build_user_graph_codes_louvain(
        seqs,
        train_user_ids=train_uids,
        val_user_ids=None,
        test_user_ids=test_uids,
        n_items=12,
        cfg=cfg,
        seed=0,
    )
    assert art.train_codes.shape == (8, 3)
    assert art.train_codes.dtype == np.int64
    assert art.test_codes.shape == (3, 3)
    assert art.metadata["method"] == "recursive_louvain"
    assert art.metadata["depth"] == 3
    assert "modularity_per_level" in art.metadata


def test_build_item_graph_codes_louvain_shape():
    seqs = _toy_train_sequences(n_users=6, n_items=10)
    cfg = RecursiveLouvainConfig(depth=2, resolution=1.0, min_cluster_size=1, seed=0)
    art = build_item_graph_codes_louvain(
        seqs, n_items=10, cfg=cfg, seed=0,
    )
    assert art.item_codes.shape == (10, 2)
    assert art.metadata["depth"] == 2




def test_save_user_graph_codes_round_trip():
    art = GraphCodesArtifacts(
        train_codes=np.array([[1, 2, 3]], dtype=np.int64),
        train_user_ids=np.array([7], dtype=np.int64),
        val_codes=np.array([[0, 0, 0]], dtype=np.int64),
        val_user_ids=np.array([8], dtype=np.int64),
        test_codes=None,
        test_user_ids=None,
        metadata={"kind": "user_codes", "method": "fake", "D": 3},
    )
    with tempfile.TemporaryDirectory() as td:
        out = save_user_graph_codes(Path(td) / "run", art)
        assert (out / "train_codes.npy").exists()
        assert (out / "val_codes.npy").exists()
        assert not (out / "test_codes.npy").exists()
        meta = json.loads((out / "extraction.json").read_text(encoding="utf-8"))
        assert meta["kind"] == "user_codes"
        np.testing.assert_array_equal(np.load(out / "train_codes.npy"), art.train_codes)


def test_save_item_graph_codes_round_trip():
    art = ItemGraphCodesArtifacts(
        item_codes=np.array([[0, 0], [1, 1]], dtype=np.int64),
        item_ids=np.array([0, 1], dtype=np.int64),
        item_embeddings=np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
        metadata={"kind": "item_codes", "method": "fake", "D": 2},
    )
    with tempfile.TemporaryDirectory() as td:
        out = save_item_graph_codes(Path(td) / "run", art)
        assert (out / "item_codes.npy").exists()
        assert (out / "item_ids.npy").exists()
        assert (out / "item_embeddings.npy").exists()
        meta = json.loads((out / "extraction.json").read_text(encoding="utf-8"))
        assert meta["D"] == 2




def test_default_graph_run_name_n2v():
    assert default_graph_run_name(method="n2v", side="user", branching=(16, 8, 8), seed=42) \
        == "hsk_n2v_user_B16-8-8_m5_seed42"
    assert default_graph_run_name(method="n2v", side="item", branching=(16, 8, 8), seed=43) \
        == "hsk_n2v_item_B16-8-8_m5_seed43"


def test_default_graph_run_name_louvain():
    assert default_graph_run_name(method="louvain", side="user", depth=3, seed=42) \
        == "louvain_user_D3_seed42"
    assert default_graph_run_name(method="louvain", side="item", depth=3, seed=44) \
        == "louvain_item_D3_seed44"


def test_default_graph_run_name_invalid_method():
    with pytest.raises(ValueError):
        default_graph_run_name(method="bogus", side="user", branching=(2, 2), seed=0)


def test_default_graph_run_name_invalid_side():
    with pytest.raises(ValueError):
        default_graph_run_name(method="n2v", side="thing", branching=(2, 2), seed=0)
