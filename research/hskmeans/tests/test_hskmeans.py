from __future__ import annotations

import numpy as np
import torch

from research.hskmeans.analysis import prefix_neighbor_capture
from research.hskmeans.extract import extract_codes
from research.hskmeans.model import HSKMeansQuantizer
from research.hskmeans.trainer import HSKMeansTrainerConfig, fit_hskmeans


def _clustered(seed: int = 0, n_per_cluster: int = 25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    chunks = []
    for c in centers:
        chunks.append(c + 0.05 * rng.standard_normal((n_per_cluster, 4)).astype(np.float32))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _fit(branching=(2, 2), min_cluster_size: int = 5):
    X = _clustered()
    model = HSKMeansQuantizer(d=X.shape[1], branching=list(branching))
    result = fit_hskmeans(
        model,
        X,
        HSKMeansTrainerConfig(
            seed=7,
            n_init=2,
            max_iter=50,
            min_cluster_size=min_cluster_size,
            log_every_level=False,
        ),
    )
    return model, X, result


def test_fit_encode_forward_shapes():
    model, X, result = _fit()
    assert model.is_fitted()
    assert result.nodes_per_level == model.nodes_per_level
    assert model.D == 2
    assert model.code_vocab_size >= max(model.nodes_per_level)

    out = model(torch.from_numpy(X))
    assert out["codes"].shape == (X.shape[0], 2)
    assert out["z_q"].shape == X.shape
    assert len(out["quantized_per_level"]) == 2
    assert len(out["residuals_per_level"]) == 3
    assert int(out["codes"][:, 0].max()) < model.nodes_per_level[0]
    assert int(out["codes"][:, 1].max()) < model.nodes_per_level[1]


def test_reconstruct_matches_forward_deepest_centroid():
    model, X, _ = _fit()
    z = torch.from_numpy(X)
    out = model(z)
    zq = model.reconstruct(out["codes"])
    assert torch.allclose(out["z_q"], zq)


def test_reload_from_state_dict_preserves_codes():
    model, X, _ = _fit()
    z = torch.from_numpy(X)
    codes_before = model.encode(z)

    reloaded = HSKMeansQuantizer(
        d=X.shape[1],
        branching=model.branching,
        nodes_per_level=model.nodes_per_level,
    )
    reloaded.load_state_dict(model.state_dict())
    reloaded.mark_fitted()
    codes_after = reloaded.encode(z)
    assert torch.equal(codes_before, codes_after)


def test_min_cluster_size_prevents_full_singleton_tree():
    model, X, _ = _fit(branching=(32, 32), min_cluster_size=10)
    out = model(torch.from_numpy(X))
    n_leaf_groups = len(np.unique(out["codes"][:, -1].numpy()))
    assert n_leaf_groups < X.shape[0]


def test_extract_codes_batches_match_direct_encode():
    model, X, _ = _fit()
    direct = model.encode(torch.from_numpy(X)).numpy()
    batched = extract_codes(model, X, batch_size=17, device="cpu")
    assert np.array_equal(direct, batched)


def test_prefix_neighbor_capture_reports_lift():
    model, X, _ = _fit()
    codes = model.encode(torch.from_numpy(X)).numpy()
    rows = prefix_neighbor_capture(X, codes, neighbor_ks=[5])
    assert rows
    deepest = [r for r in rows if r["prefix_k"] == model.D and r["neighbor_k"] == 5][0]
    assert deepest["mean_recall_at_k"] > 0.5
    assert deepest["lift"] > 1.0
