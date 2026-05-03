"""Graph-based collaborative semantic IDs."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from scipy.sparse import csr_matrix

from research.hskmeans.model import HSKMeansQuantizer
from research.hskmeans.trainer import (
    HSKMeansFitResult,
    HSKMeansTrainerConfig,
    fit_hskmeans,
)

logger = logging.getLogger(__name__)




def _user_node(uid: int) -> tuple[str, int]:
    return ("u", int(uid))


def _item_node(iid: int) -> tuple[str, int]:
    return ("i", int(iid))


def build_bipartite_graph(
    train_sequences: dict[int, np.ndarray],
    n_items: int,
    *,
    weight_mode: str = "count",
    min_user_degree: int = 1,
    min_item_degree: int = 1,
) -> nx.Graph:
    """Build a weighted bipartite user-item graph from train sequences."""
    if weight_mode not in ("count", "binary"):
        raise ValueError(f"weight_mode must be 'count' or 'binary', got {weight_mode!r}")

    G = nx.Graph()
    item_user_counts: dict[int, int] = {}
    user_item_counts: dict[int, int] = {}

    for uid, items in train_sequences.items():
        if items.size == 0:
            continue
        unique, counts = np.unique(items.astype(np.int64), return_counts=True)
        if unique.size < min_user_degree:
            continue
        u_node = _user_node(uid)
        for iid, cnt in zip(unique.tolist(), counts.tolist(), strict=True):
            assert 0 <= iid < n_items, f"item id {iid} out of dense range [0, {n_items})"
            i_node = _item_node(iid)
            w = int(cnt) if weight_mode == "count" else 1
            G.add_edge(u_node, i_node, weight=float(w))
            item_user_counts[iid] = item_user_counts.get(iid, 0) + 1
            user_item_counts[uid] = user_item_counts.get(uid, 0) + 1

    if min_item_degree > 1:
        to_remove = [_item_node(iid) for iid, c in item_user_counts.items() if c < min_item_degree]
        G.remove_nodes_from(to_remove)
    if min_user_degree > 1:
        to_remove = [_user_node(uid) for uid, c in user_item_counts.items() if c < min_user_degree]
        G.remove_nodes_from(to_remove)

    G.remove_nodes_from(list(nx.isolates(G)))

    n_users = sum(1 for n in G.nodes if n[0] == "u")
    n_items_in_graph = sum(1 for n in G.nodes if n[0] == "i")
    logger.info(
        "bipartite graph | nodes=%d (users=%d, items=%d) edges=%d weight_mode=%s",
        G.number_of_nodes(), n_users, n_items_in_graph, G.number_of_edges(), weight_mode,
    )
    return G




@dataclass
class Node2VecConfig:
    dim: int = 128
    walk_length: int = 20
    n_walks_per_node: int = 2
    p_return: float = 1.0
    q_inout: float = 1.0
    window: int = 5
    n_epochs: int = 1
    n_negatives: int = 5
    batch_size: int = 16384
    learning_rate: float = 0.025
    seed: int = 42
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def biased_random_walks(
    G: nx.Graph,
    *,
    n_walks_per_node: int,
    walk_length: int,
    p_return: float,
    q_inout: float,
    seed: int,
) -> list[list[Any]]:
    """Generate Node2Vec-style biased random walks."""
    rng = np.random.default_rng(int(seed))
    nodes_sorted = sorted(G.nodes, key=lambda n: (n[0], n[1]))

    nb_lookup: dict[Any, tuple[list[Any], np.ndarray, np.ndarray, frozenset[Any]]] = {}
    for n in G.nodes:
        nbrs = list(G.neighbors(n))
        if not nbrs:
            nb_lookup[n] = ([], np.array([], dtype=np.float64), np.array([], dtype=np.float64), frozenset())
            continue
        ws = np.array([float(G[n][nb].get("weight", 1.0)) for nb in nbrs], dtype=np.float64)
        cum = np.cumsum(ws)
        nb_lookup[n] = (nbrs, ws, cum, frozenset(nbrs))

    walks: list[list[Any]] = []
    is_unbiased = bool(np.isclose(p_return, 1.0) and np.isclose(q_inout, 1.0))
    inv_p = 1.0 / float(p_return)
    inv_q = 1.0 / float(q_inout)

    def _weighted_choice(cum: np.ndarray) -> int:
        u = float(rng.random()) * float(cum[-1])
        return int(np.searchsorted(cum, u, side="right"))

    for _walk_i in range(int(n_walks_per_node)):
        order = rng.permutation(len(nodes_sorted))
        for idx in order:
            start = nodes_sorted[int(idx)]
            walk = [start]
            cur_nbrs, cur_ws, cur_cum, _ = nb_lookup[start]
            if not cur_nbrs:
                walks.append(walk)
                continue
            choice_idx = _weighted_choice(cur_cum)
            prev = start
            cur = cur_nbrs[choice_idx]
            walk.append(cur)
            for _ in range(int(walk_length) - 2):
                cur_nbrs, cur_ws, cur_cum, _ = nb_lookup[cur]
                if not cur_nbrs:
                    break
                if is_unbiased:
                    next_idx = _weighted_choice(cur_cum)
                else:
                    _, _, _, prev_nb_set = nb_lookup[prev]
                    bias = np.empty_like(cur_ws)
                    for j, nb in enumerate(cur_nbrs):
                        if nb == prev:
                            bias[j] = cur_ws[j] * inv_p
                        elif nb in prev_nb_set:
                            bias[j] = cur_ws[j]
                        else:
                            bias[j] = cur_ws[j] * inv_q
                    bias_sum = float(bias.sum())
                    if bias_sum <= 0:
                        break
                    next_idx = int(np.searchsorted(np.cumsum(bias), rng.random() * bias_sum, side="right"))
                prev, cur = cur, cur_nbrs[next_idx]
                walk.append(cur)
            walks.append(walk)

    n_tokens = sum(len(w) for w in walks)
    logger.info(
        "biased walks | n_walks=%d total_tokens=%d mean_len=%.1f",
        len(walks), n_tokens, n_tokens / max(len(walks), 1),
    )
    return walks


def _build_node_index(walks: list[list[Any]]) -> tuple[dict[Any, int], list[Any]]:
    seen: dict[Any, int] = {}
    order: list[Any] = []
    for walk in walks:
        for n in walk:
            if n not in seen:
                seen[n] = len(order)
                order.append(n)
    return seen, order


class _SkipGramModel(torch.nn.Module):
    def __init__(self, n_nodes: int, dim: int):
        super().__init__()
        self.target = torch.nn.Embedding(n_nodes, dim)
        self.context = torch.nn.Embedding(n_nodes, dim)
        bound = 0.5 / float(dim)
        torch.nn.init.uniform_(self.target.weight, -bound, bound)
        torch.nn.init.zeros_(self.context.weight)

    def forward(
        self, target_idx: torch.Tensor, pos_idx: torch.Tensor, neg_idx: torch.Tensor
    ) -> torch.Tensor:
        t = self.target(target_idx)
        p = self.context(pos_idx)
        n = self.context(neg_idx)
        pos_score = (t * p).sum(dim=-1)
        neg_score = torch.einsum("bd,bkd->bk", t, n)
        loss_pos = -torch.nn.functional.logsigmoid(pos_score)
        loss_neg = -torch.nn.functional.logsigmoid(-neg_score).sum(dim=-1)
        return (loss_pos + loss_neg).mean()


def train_skipgram(
    walks: list[list[Any]],
    *,
    cfg: Node2VecConfig,
) -> dict[Any, np.ndarray]:
    """Train SkipGram with negative sampling on the walk corpus."""
    device = _resolve_device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    rng = np.random.default_rng(int(cfg.seed))

    node_to_idx, idx_to_node = _build_node_index(walks)
    n_nodes = len(idx_to_node)
    logger.info(
        "skipgram | n_nodes=%d dim=%d device=%s window=%d epochs=%d",
        n_nodes, cfg.dim, device, cfg.window, cfg.n_epochs,
    )

    window = int(cfg.window)
    pair_chunks: list[np.ndarray] = []
    t0_pairs = time.time()
    for walk in walks:
        L = len(walk)
        if L < 2:
            continue
        walk_idx = np.fromiter(
            (node_to_idx[n] for n in walk), dtype=np.int64, count=L
        )
        for offset in range(1, min(window, L - 1) + 1):
            left = walk_idx[:-offset]
            right = walk_idx[offset:]
            pair_chunks.append(np.stack([left, right], axis=0))
            pair_chunks.append(np.stack([right, left], axis=0))
    if not pair_chunks:
        raise RuntimeError("no skip-gram pairs generated; walks empty?")
    pairs = np.concatenate(pair_chunks, axis=1)
    targets = pairs[0]
    positives = pairs[1]
    n_pairs = targets.shape[0]
    logger.info(
        "skipgram pairs | n=%d build_wallclock=%.1fs",
        n_pairs, time.time() - t0_pairs,
    )

    model = _SkipGramModel(n_nodes=n_nodes, dim=int(cfg.dim)).to(device)
    optim = torch.optim.SparseAdam(model.parameters(), lr=float(cfg.learning_rate)) \
        if False else torch.optim.Adam(model.parameters(), lr=float(cfg.learning_rate))

    K_neg = int(cfg.n_negatives)
    bs = int(cfg.batch_size)
    n_batches = (n_pairs + bs - 1) // bs

    for epoch in range(int(cfg.n_epochs)):
        order = rng.permutation(n_pairs)
        targets_e = targets[order]
        positives_e = positives[order]
        running = 0.0
        t0 = time.time()
        for b in range(n_batches):
            lo = b * bs
            hi = min(n_pairs, lo + bs)
            t_b = torch.from_numpy(targets_e[lo:hi]).to(device)
            p_b = torch.from_numpy(positives_e[lo:hi]).to(device)
            neg = rng.integers(low=0, high=n_nodes, size=(hi - lo, K_neg)).astype(np.int64)
            n_b = torch.from_numpy(neg).to(device)
            loss = model(t_b, p_b, n_b)
            optim.zero_grad()
            loss.backward()
            optim.step()
            running += float(loss.detach().item()) * (hi - lo)
        logger.info(
            "epoch %d/%d | loss=%.4f wallclock=%.1fs",
            epoch + 1, cfg.n_epochs, running / n_pairs, time.time() - t0,
        )

    embs = model.target.weight.detach().cpu().numpy().astype(np.float32)
    out = {idx_to_node[i]: embs[i].copy() for i in range(n_nodes)}
    return out




@dataclass
class RecursiveLouvainConfig:
    depth: int = 3
    resolution: float = 1.0
    min_cluster_size: int = 5
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class LouvainResult:
    node_codes: dict[Any, tuple[int, ...]]
    modularity_per_level: list[float] = field(default_factory=list)
    nodes_per_level: list[int] = field(default_factory=list)


def recursive_louvain(
    G: nx.Graph,
    *,
    cfg: RecursiveLouvainConfig,
) -> LouvainResult:
    """Run Louvain recursively to produce depth-``cfg.depth`` codes."""
    if cfg.depth < 1:
        raise ValueError(f"depth must be ≥ 1, got {cfg.depth}")

    communities_lvl: list[set[Any]] = list(
        nx.community.louvain_communities(
            G, weight="weight", resolution=float(cfg.resolution), seed=int(cfg.seed),
        )
    )
    modularity = nx.community.modularity(
        G, communities_lvl, weight="weight", resolution=float(cfg.resolution)
    )
    communities_lvl = sorted(
        communities_lvl,
        key=lambda c: (-len(c), min((str(n) for n in c), default="")),
    )
    code_at_level: list[dict[Any, int]] = []
    code_at_level.append({n: i for i, c in enumerate(communities_lvl) for n in c})

    nodes_per_level = [len(communities_lvl)]
    modularity_per_level = [float(modularity)]
    logger.info(
        "louvain L%d | communities=%d modularity=%.4f",
        1, len(communities_lvl), modularity,
    )

    for lvl in range(2, int(cfg.depth) + 1):
        next_codes: dict[Any, int] = {}
        next_communities: list[set[Any]] = []
        agg_modularity = 0.0
        agg_modularity_weight = 0
        for parent_idx, parent_comm in enumerate(communities_lvl):
            sub = G.subgraph(parent_comm).copy()
            if sub.number_of_nodes() < cfg.min_cluster_size or sub.number_of_edges() == 0:
                next_communities.append(set(parent_comm))
                for n in parent_comm:
                    next_codes[n] = 0
                continue
            child_communities = list(
                nx.community.louvain_communities(
                    sub, weight="weight", resolution=float(cfg.resolution),
                    seed=int(cfg.seed) + parent_idx + lvl * 1000,
                )
            )
            if len(child_communities) <= 1:
                next_communities.append(set(parent_comm))
                for n in parent_comm:
                    next_codes[n] = 0
                continue
            child_communities = sorted(
                child_communities,
                key=lambda c: (-len(c), min((str(n) for n in c), default="")),
            )
            try:
                m = nx.community.modularity(
                    sub, child_communities, weight="weight", resolution=float(cfg.resolution)
                )
                agg_modularity += float(m) * sub.number_of_edges()
                agg_modularity_weight += sub.number_of_edges()
            except (ZeroDivisionError, ValueError):
                pass
            for child_idx, child_comm in enumerate(child_communities):
                next_communities.append(set(child_comm))
                for n in child_comm:
                    next_codes[n] = int(child_idx)
        code_at_level.append(next_codes)
        nodes_per_level.append(len(next_communities))
        if agg_modularity_weight > 0:
            modularity_per_level.append(agg_modularity / agg_modularity_weight)
        else:
            modularity_per_level.append(0.0)
        logger.info(
            "louvain L%d | sub-communities=%d modularity_w=%.4f",
            lvl, len(next_communities), modularity_per_level[-1],
        )
        communities_lvl = next_communities

    all_nodes = list(G.nodes)
    node_codes: dict[Any, tuple[int, ...]] = {}
    for n in all_nodes:
        codes = tuple(code_at_level[i].get(n, 0) for i in range(int(cfg.depth)))
        node_codes[n] = codes

    return LouvainResult(
        node_codes=node_codes,
        modularity_per_level=modularity_per_level,
        nodes_per_level=nodes_per_level,
    )




def _l2_normalize(x: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, eps)


def collect_node_vectors(
    node_embeddings: dict[Any, np.ndarray],
    ids: np.ndarray,
    kind: str,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack node embeddings for the given user/item ids."""
    n = ids.shape[0]
    vecs = np.zeros((n, int(dim)), dtype=np.float32)
    missing = np.zeros(n, dtype=bool)
    for i, raw in enumerate(ids.tolist()):
        node = (kind, int(raw))
        emb = node_embeddings.get(node)
        if emb is None:
            missing[i] = True
        else:
            vecs[i] = emb
    return vecs, missing


def collect_node_codes(
    node_codes: dict[Any, tuple[int, ...]],
    ids: np.ndarray,
    kind: str,
    depth: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack Louvain codes for the given user/item ids."""
    n = ids.shape[0]
    codes = np.zeros((n, int(depth)), dtype=np.int64)
    missing = np.zeros(n, dtype=bool)
    for i, raw in enumerate(ids.tolist()):
        node = (kind, int(raw))
        c = node_codes.get(node)
        if c is None:
            missing[i] = True
        else:
            codes[i] = np.asarray(c, dtype=np.int64)
    return codes, missing




@dataclass
class GraphCodesArtifacts:
    train_codes: np.ndarray
    train_user_ids: np.ndarray
    val_codes: np.ndarray | None
    val_user_ids: np.ndarray | None
    test_codes: np.ndarray | None
    test_user_ids: np.ndarray | None
    metadata: dict[str, Any]


@dataclass
class ItemGraphCodesArtifacts:
    item_codes: np.ndarray
    item_ids: np.ndarray
    item_embeddings: np.ndarray | None
    metadata: dict[str, Any]


def fit_user_n2v_substrate(
    train_sequences: dict[int, np.ndarray],
    *,
    n_items: int,
    n2v_cfg: Node2VecConfig,
) -> tuple[dict[Any, np.ndarray], nx.Graph]:
    """Train Node2Vec on bipartite graph and return ``{node: emb}``."""
    G = build_bipartite_graph(train_sequences, n_items=n_items)
    walks = biased_random_walks(
        G,
        n_walks_per_node=n2v_cfg.n_walks_per_node,
        walk_length=n2v_cfg.walk_length,
        p_return=n2v_cfg.p_return,
        q_inout=n2v_cfg.q_inout,
        seed=n2v_cfg.seed,
    )
    node_embeddings = train_skipgram(walks, cfg=n2v_cfg)
    return node_embeddings, G


def build_user_graph_codes_n2v(
    train_sequences: dict[int, np.ndarray],
    *,
    train_user_ids: np.ndarray,
    val_user_ids: np.ndarray | None,
    test_user_ids: np.ndarray | None,
    n_items: int,
    branching: tuple[int, ...] = (16, 8, 8),
    min_cluster_size: int = 5,
    n2v_cfg: Node2VecConfig | None = None,
    seed: int = 42,
) -> GraphCodesArtifacts:
    """Build user codes via Node2Vec → fit_hskmeans (Method A, user side)."""
    n2v_cfg = n2v_cfg or Node2VecConfig(seed=seed)
    n2v_cfg.seed = int(seed)

    node_embeddings, _G = fit_user_n2v_substrate(
        train_sequences, n_items=n_items, n2v_cfg=n2v_cfg
    )

    train_vecs, train_miss = collect_node_vectors(
        node_embeddings, train_user_ids, kind="u", dim=n2v_cfg.dim
    )
    train_vecs = _l2_normalize(train_vecs)
    if val_user_ids is not None:
        val_vecs, val_miss = collect_node_vectors(
            node_embeddings, val_user_ids, kind="u", dim=n2v_cfg.dim
        )
        val_vecs = _l2_normalize(val_vecs)
    else:
        val_vecs, val_miss = None, None
    if test_user_ids is not None:
        test_vecs, test_miss = collect_node_vectors(
            node_embeddings, test_user_ids, kind="u", dim=n2v_cfg.dim
        )
        test_vecs = _l2_normalize(test_vecs)
    else:
        test_vecs, test_miss = None, None

    branching_list = [int(k) for k in branching]
    model = HSKMeansQuantizer(d=int(n2v_cfg.dim), branching=branching_list)
    fit_cfg = HSKMeansTrainerConfig(
        seed=int(seed),
        n_init=5,
        max_iter=100,
        min_cluster_size=int(min_cluster_size),
        log_every_level=True,
    )
    fit_result: HSKMeansFitResult = fit_hskmeans(model, train_vecs, fit_cfg)

    with torch.no_grad():
        train_codes = model.encode(torch.from_numpy(train_vecs).to(torch.float32)) \
            .cpu().numpy().astype(np.int64)
        val_codes = (
            model.encode(torch.from_numpy(val_vecs).to(torch.float32))
            .cpu().numpy().astype(np.int64)
            if val_vecs is not None else None
        )
        test_codes = (
            model.encode(torch.from_numpy(test_vecs).to(torch.float32))
            .cpu().numpy().astype(np.int64)
            if test_vecs is not None else None
        )

    metadata: dict[str, Any] = {
        "kind": "user_codes",
        "method": "n2v_then_hsk",
        "tokenizer": "hskmeans",
        "branching": branching_list,
        "branching_tag": "-".join(str(k) for k in branching_list),
        "min_cluster_size": int(min_cluster_size),
        "seed": int(seed),
        "D": len(branching_list),
        "nodes_per_level": list(fit_result.nodes_per_level),
        "code_vocab_size": int(fit_result.code_vocab_size),
        "leaf_vocab_size": int(fit_result.leaf_vocab_size),
        "train_recon_mse": float(fit_result.train_recon_mse),
        "train_mean_cos": float(fit_result.train_mean_cos),
        "n2v_config": n2v_cfg.to_dict(),
        "n_train_users": int(train_user_ids.shape[0]),
        "n_val_users": int(val_user_ids.shape[0]) if val_user_ids is not None else 0,
        "n_test_users": int(test_user_ids.shape[0]) if test_user_ids is not None else 0,
        "cold_start_train": int(train_miss.sum()),
        "cold_start_val": int(val_miss.sum()) if val_miss is not None else 0,
        "cold_start_test": int(test_miss.sum()) if test_miss is not None else 0,
    }

    return GraphCodesArtifacts(
        train_codes=train_codes,
        train_user_ids=train_user_ids.astype(np.int64),
        val_codes=val_codes,
        val_user_ids=val_user_ids.astype(np.int64) if val_user_ids is not None else None,
        test_codes=test_codes,
        test_user_ids=test_user_ids.astype(np.int64) if test_user_ids is not None else None,
        metadata=metadata,
    )


def build_item_graph_codes_n2v(
    train_sequences: dict[int, np.ndarray],
    *,
    n_items: int,
    branching: tuple[int, ...] = (16, 8, 8),
    min_cluster_size: int = 5,
    n2v_cfg: Node2VecConfig | None = None,
    seed: int = 42,
    save_embeddings: bool = True,
) -> ItemGraphCodesArtifacts:
    """Build item codes via Node2Vec → fit_hskmeans (Method A, item side)."""
    n2v_cfg = n2v_cfg or Node2VecConfig(seed=seed)
    n2v_cfg.seed = int(seed)

    node_embeddings, _G = fit_user_n2v_substrate(
        train_sequences, n_items=n_items, n2v_cfg=n2v_cfg
    )

    item_ids = np.arange(n_items, dtype=np.int64)
    item_vecs, item_miss = collect_node_vectors(
        node_embeddings, item_ids, kind="i", dim=n2v_cfg.dim
    )
    item_vecs = _l2_normalize(item_vecs)

    branching_list = [int(k) for k in branching]
    model = HSKMeansQuantizer(d=int(n2v_cfg.dim), branching=branching_list)
    fit_cfg = HSKMeansTrainerConfig(
        seed=int(seed),
        n_init=5,
        max_iter=100,
        min_cluster_size=int(min_cluster_size),
        log_every_level=True,
    )
    fit_result: HSKMeansFitResult = fit_hskmeans(model, item_vecs, fit_cfg)
    with torch.no_grad():
        item_codes = (
            model.encode(torch.from_numpy(item_vecs).to(torch.float32))
            .cpu().numpy().astype(np.int64)
        )

    metadata: dict[str, Any] = {
        "kind": "item_codes",
        "method": "n2v_then_hsk",
        "tokenizer": "hskmeans",
        "branching": branching_list,
        "branching_tag": "-".join(str(k) for k in branching_list),
        "min_cluster_size": int(min_cluster_size),
        "seed": int(seed),
        "D": len(branching_list),
        "nodes_per_level": list(fit_result.nodes_per_level),
        "code_vocab_size": int(fit_result.code_vocab_size),
        "leaf_vocab_size": int(fit_result.leaf_vocab_size),
        "train_recon_mse": float(fit_result.train_recon_mse),
        "train_mean_cos": float(fit_result.train_mean_cos),
        "n2v_config": n2v_cfg.to_dict(),
        "n_items": int(n_items),
        "cold_start_items": int(item_miss.sum()),
    }

    return ItemGraphCodesArtifacts(
        item_codes=item_codes,
        item_ids=item_ids,
        item_embeddings=item_vecs if save_embeddings else None,
        metadata=metadata,
    )




def _louvain_codes_to_global(
    node_codes: dict[Any, tuple[int, ...]],
) -> tuple[dict[Any, np.ndarray], list[int], list[int]]:
    """Map per-parent local codes to globally-unique level codes."""
    if not node_codes:
        return {}, [], []
    sample = next(iter(node_codes.values()))
    D = len(sample)
    nodes_sorted = sorted(node_codes.keys(), key=lambda n: (n[0], n[1]))

    level_maps: list[dict[tuple[int, ...], int]] = [dict() for _ in range(D)]
    out: dict[Any, np.ndarray] = {}
    for node in nodes_sorted:
        local_codes = node_codes[node]
        global_codes = np.zeros(D, dtype=np.int64)
        for lvl in range(D):
            key = tuple(int(x) for x in local_codes[: lvl + 1])
            if key not in level_maps[lvl]:
                level_maps[lvl][key] = len(level_maps[lvl])
            global_codes[lvl] = level_maps[lvl][key]
        out[node] = global_codes

    nodes_per_level_global = [len(m) for m in level_maps]
    return out, nodes_per_level_global, nodes_per_level_global


def fit_louvain_substrate(
    train_sequences: dict[int, np.ndarray],
    *,
    n_items: int,
    cfg: RecursiveLouvainConfig,
) -> tuple[LouvainResult, dict[Any, np.ndarray], list[int]]:
    """Build bipartite graph and run recursive Louvain. Returns globally"""
    G = build_bipartite_graph(train_sequences, n_items=n_items)
    res = recursive_louvain(G, cfg=cfg)
    global_codes, nodes_per_level_global, _ = _louvain_codes_to_global(res.node_codes)
    return res, global_codes, nodes_per_level_global


def build_user_graph_codes_louvain(
    train_sequences: dict[int, np.ndarray],
    *,
    train_user_ids: np.ndarray,
    val_user_ids: np.ndarray | None,
    test_user_ids: np.ndarray | None,
    n_items: int,
    cfg: RecursiveLouvainConfig | None = None,
    seed: int = 42,
) -> GraphCodesArtifacts:
    """Build user codes via recursive Louvain (Method B, user side)."""
    cfg = cfg or RecursiveLouvainConfig(seed=seed)
    cfg.seed = int(seed)

    res, global_codes, nodes_per_level = fit_louvain_substrate(
        train_sequences, n_items=n_items, cfg=cfg
    )

    train_codes_arr, train_miss = collect_node_codes(
        global_codes, train_user_ids, kind="u", depth=cfg.depth
    )
    if val_user_ids is not None:
        val_codes_arr, val_miss = collect_node_codes(
            global_codes, val_user_ids, kind="u", depth=cfg.depth
        )
    else:
        val_codes_arr, val_miss = None, None
    if test_user_ids is not None:
        test_codes_arr, test_miss = collect_node_codes(
            global_codes, test_user_ids, kind="u", depth=cfg.depth
        )
    else:
        test_codes_arr, test_miss = None, None

    metadata: dict[str, Any] = {
        "kind": "user_codes",
        "method": "recursive_louvain",
        "tokenizer": "louvain",
        "depth": int(cfg.depth),
        "branching": [],
        "branching_tag": f"D{int(cfg.depth)}",
        "min_cluster_size": int(cfg.min_cluster_size),
        "resolution": float(cfg.resolution),
        "seed": int(seed),
        "D": int(cfg.depth),
        "nodes_per_level": nodes_per_level,
        "code_vocab_size": int(nodes_per_level[-1]) if nodes_per_level else 0,
        "leaf_vocab_size": int(nodes_per_level[-1]) if nodes_per_level else 0,
        "modularity_per_level": [float(m) for m in res.modularity_per_level],
        "n_train_users": int(train_user_ids.shape[0]),
        "n_val_users": int(val_user_ids.shape[0]) if val_user_ids is not None else 0,
        "n_test_users": int(test_user_ids.shape[0]) if test_user_ids is not None else 0,
        "cold_start_train": int(train_miss.sum()),
        "cold_start_val": int(val_miss.sum()) if val_miss is not None else 0,
        "cold_start_test": int(test_miss.sum()) if test_miss is not None else 0,
    }

    return GraphCodesArtifacts(
        train_codes=train_codes_arr,
        train_user_ids=train_user_ids.astype(np.int64),
        val_codes=val_codes_arr,
        val_user_ids=val_user_ids.astype(np.int64) if val_user_ids is not None else None,
        test_codes=test_codes_arr,
        test_user_ids=test_user_ids.astype(np.int64) if test_user_ids is not None else None,
        metadata=metadata,
    )


def build_item_graph_codes_louvain(
    train_sequences: dict[int, np.ndarray],
    *,
    n_items: int,
    cfg: RecursiveLouvainConfig | None = None,
    seed: int = 42,
) -> ItemGraphCodesArtifacts:
    """Build item codes via recursive Louvain (Method B, item side)."""
    cfg = cfg or RecursiveLouvainConfig(seed=seed)
    cfg.seed = int(seed)

    res, global_codes, nodes_per_level = fit_louvain_substrate(
        train_sequences, n_items=n_items, cfg=cfg
    )

    item_ids = np.arange(n_items, dtype=np.int64)
    item_codes, item_miss = collect_node_codes(
        global_codes, item_ids, kind="i", depth=cfg.depth
    )

    metadata: dict[str, Any] = {
        "kind": "item_codes",
        "method": "recursive_louvain",
        "tokenizer": "louvain",
        "depth": int(cfg.depth),
        "branching": [],
        "branching_tag": f"D{int(cfg.depth)}",
        "min_cluster_size": int(cfg.min_cluster_size),
        "resolution": float(cfg.resolution),
        "seed": int(seed),
        "D": int(cfg.depth),
        "nodes_per_level": nodes_per_level,
        "code_vocab_size": int(nodes_per_level[-1]) if nodes_per_level else 0,
        "leaf_vocab_size": int(nodes_per_level[-1]) if nodes_per_level else 0,
        "modularity_per_level": [float(m) for m in res.modularity_per_level],
        "n_items": int(n_items),
        "cold_start_items": int(item_miss.sum()),
    }

    return ItemGraphCodesArtifacts(
        item_codes=item_codes,
        item_ids=item_ids,
        item_embeddings=None,
        metadata=metadata,
    )




def save_user_graph_codes(out_dir: Path | str, art: GraphCodesArtifacts) -> Path:
    """Save user codes in the standard layout used by content-HSK."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.save(out_path / "train_codes.npy", art.train_codes)
    np.save(out_path / "train_user_ids.npy", art.train_user_ids)
    if art.val_codes is not None and art.val_user_ids is not None:
        np.save(out_path / "val_codes.npy", art.val_codes)
        np.save(out_path / "val_user_ids.npy", art.val_user_ids)
    if art.test_codes is not None and art.test_user_ids is not None:
        np.save(out_path / "test_codes.npy", art.test_codes)
        np.save(out_path / "test_user_ids.npy", art.test_user_ids)
    with (out_path / "extraction.json").open("w", encoding="utf-8") as fh:
        json.dump(art.metadata, fh, indent=2, ensure_ascii=False)
    return out_path


def save_item_graph_codes(out_dir: Path | str, art: ItemGraphCodesArtifacts) -> Path:
    """Save item codes in the standard layout used by content-HSK."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.save(out_path / "item_codes.npy", art.item_codes)
    np.save(out_path / "item_ids.npy", art.item_ids)
    if art.item_embeddings is not None:
        np.save(out_path / "item_embeddings.npy", art.item_embeddings)
    with (out_path / "extraction.json").open("w", encoding="utf-8") as fh:
        json.dump(art.metadata, fh, indent=2, ensure_ascii=False)
    return out_path


def default_graph_run_name(
    *,
    method: str,
    side: str,
    branching: tuple[int, ...] | list[int] | None = None,
    depth: int | None = None,
    min_cluster_size: int = 5,
    seed: int = 42,
) -> str:
    """Canonical artefact directory name for a graph-codes run."""
    method = method.lower()
    side = side.lower()
    if side not in ("user", "item"):
        raise ValueError(f"side must be 'user' or 'item', got {side!r}")
    if method == "n2v":
        if branching is None:
            raise ValueError("branching must be provided for method='n2v'")
        tag = "-".join(str(k) for k in branching)
        return f"hsk_n2v_{side}_B{tag}_m{int(min_cluster_size)}_seed{int(seed)}"
    if method == "louvain":
        if depth is None:
            raise ValueError("depth must be provided for method='louvain'")
        return f"louvain_{side}_D{int(depth)}_seed{int(seed)}"
    raise ValueError(f"unknown method {method!r} (expected 'n2v' or 'louvain')")


__all__ = [
    "Node2VecConfig",
    "RecursiveLouvainConfig",
    "GraphCodesArtifacts",
    "ItemGraphCodesArtifacts",
    "LouvainResult",
    "build_bipartite_graph",
    "biased_random_walks",
    "train_skipgram",
    "recursive_louvain",
    "collect_node_vectors",
    "collect_node_codes",
    "fit_user_n2v_substrate",
    "fit_louvain_substrate",
    "build_user_graph_codes_n2v",
    "build_item_graph_codes_n2v",
    "build_user_graph_codes_louvain",
    "build_item_graph_codes_louvain",
    "save_user_graph_codes",
    "save_item_graph_codes",
    "default_graph_run_name",
]
