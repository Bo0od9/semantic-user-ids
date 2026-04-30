"""Basic tests for ``RKMeansQuantizer`` (plain mode)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from research.rkmeans.model import RKMeansQuantizer
from research.rkmeans.trainer import RKMeansTrainerConfig, fit_rkmeans


def _fit_small(decorrelate: bool = False, D: int = 3, K: int = 8, n: int = 200, d: int = 6, seed: int = 0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype(np.float32)
    model = RKMeansQuantizer(d=d, D=D, K=K, decorrelate=decorrelate)
    fit_rkmeans(model, X, RKMeansTrainerConfig(seed=seed, n_init=2, max_iter=50))
    return model, X


def test_forward_shapes():
    model, X = _fit_small()
    z = torch.from_numpy(X)
    out = model(z)
    assert out["z_q"].shape == z.shape
    assert out["codes"].shape == (z.shape[0], model.D)
    assert len(out["quantized_per_level"]) == model.D
    assert len(out["residuals_per_level"]) == model.D + 1


def test_forward_before_fit_fails():
    model = RKMeansQuantizer(d=4, D=2, K=8)
    with pytest.raises(AssertionError, match="not fitted"):
        model(torch.randn(3, 4))


def test_reconstruct_matches_forward():
    model, X = _fit_small()
    z = torch.from_numpy(X)
    out = model(z)
    zq_manual = model.reconstruct(out["codes"])
    assert torch.allclose(out["z_q"], zq_manual, atol=1e-5)


def test_residual_energy_nonincreasing():
    model, X = _fit_small(D=4, K=16, n=300, d=8)
    z = torch.from_numpy(X)
    out = model(z)
    for r_a, r_b in zip(out["residuals_per_level"][:-1], out["residuals_per_level"][1:]):
        e_a = (r_a ** 2).sum(dim=-1).mean().item()
        e_b = (r_b ** 2).sum(dim=-1).mean().item()
        assert e_b <= e_a + 1e-5, f"residual energy grew: {e_a} -> {e_b}"


def test_codebook_matrices_shape():
    model, _ = _fit_small(D=3, K=8, d=6)
    mats = model.codebook_matrices()
    assert mats.shape == (3, 8, 6)


def test_codes_within_K():
    model, X = _fit_small(D=3, K=8, d=6)
    z = torch.from_numpy(X)
    codes = model.encode(z)
    assert int(codes.min()) >= 0
    assert int(codes.max()) < 8


def test_encode_reconstruct_roundtrip_is_informative():
    """Reconstruct from codes must yield ``cos(z, z_q) >> 0`` (not noise)."""
    model, X = _fit_small(D=3, K=16, n=400, d=8, seed=1)
    z = torch.from_numpy(X).double()
    codes = model.encode(torch.from_numpy(X))
    zq = model.reconstruct(codes).double()
    cos = torch.nn.functional.cosine_similarity(z, zq, dim=-1)
    assert cos.mean().item() > 0.5


def test_fit_fills_all_levels():
    """After fit every level has a non-zero codebook."""
    model, _ = _fit_small(D=4, K=8, d=6)
    for lvl in range(model.D):
        cb = model._level_codebook(lvl)
        assert not torch.all(cb == 0), f"level {lvl} codebook not populated"
