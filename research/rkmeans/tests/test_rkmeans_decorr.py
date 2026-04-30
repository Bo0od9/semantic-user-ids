"""Tests for the decorrelated RK-Means quantizer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from research.rkmeans.model import RKMeansQuantizer
from research.rkmeans.trainer import RKMeansTrainerConfig, fit_rkmeans


def _make_anisotropic(n: int = 400, d: int = 8, seed: int = 0) -> np.ndarray:
    """Generate strongly anisotropic data where the first coordinate dominates."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype(np.float32)
    scales = np.ones(d, dtype=np.float32)
    scales[0] = 10.0
    return X * scales[None, :]


def test_decorr_buffers_present_and_valid():
    X = _make_anisotropic()
    model = RKMeansQuantizer(d=X.shape[1], D=3, K=16, decorrelate=True)
    fit_rkmeans(model, X, RKMeansTrainerConfig(seed=0, n_init=2, max_iter=50))

    assert hasattr(model, "means")
    assert hasattr(model, "A")
    assert hasattr(model, "A_inv")
    assert model.means.shape == (3, X.shape[1])
    assert model.A.shape == (3, X.shape[1], X.shape[1])

    for lvl in range(3):
        M = (model.A[lvl].to(torch.float64) @ model.A_inv[lvl].to(torch.float64)).numpy()
        assert np.allclose(M, np.eye(X.shape[1]), atol=1e-3)


def test_reconstruct_matches_forward_decorr():
    X = _make_anisotropic()
    model = RKMeansQuantizer(d=X.shape[1], D=3, K=16, decorrelate=True)
    fit_rkmeans(model, X, RKMeansTrainerConfig(seed=0, n_init=2, max_iter=50))
    z = torch.from_numpy(X)
    out = model(z)
    zq_manual = model.reconstruct(out["codes"])
    assert torch.allclose(out["z_q"], zq_manual, atol=1e-4)


def test_decorr_residuals_are_input_space():
    """``residuals_per_level[0]`` must equal ``z``; the last residual matches identity."""
    X = _make_anisotropic()
    model = RKMeansQuantizer(d=X.shape[1], D=3, K=16, decorrelate=True)
    fit_rkmeans(model, X, RKMeansTrainerConfig(seed=0, n_init=2, max_iter=50))
    z = torch.from_numpy(X)
    out = model(z)
    assert torch.allclose(out["residuals_per_level"][0], z, atol=1e-5)
    assert torch.allclose(
        out["residuals_per_level"][-1], z - out["z_q"], atol=1e-4
    )


def test_decorr_spreads_energy_more_evenly_than_plain():
    """On anisotropic data the decorrelated variant must spread energy more evenly across levels."""
    X = _make_anisotropic(n=800, d=10)
    z = torch.from_numpy(X)

    plain = RKMeansQuantizer(d=X.shape[1], D=3, K=16, decorrelate=False)
    fit_rkmeans(plain, X, RKMeansTrainerConfig(seed=0, n_init=2, max_iter=50))
    decorr = RKMeansQuantizer(d=X.shape[1], D=3, K=16, decorrelate=True)
    fit_rkmeans(decorr, X, RKMeansTrainerConfig(seed=0, n_init=2, max_iter=50))

    def relative_drop_l0(model: RKMeansQuantizer) -> float:
        with torch.no_grad():
            out = model(z)
        e = [float((r ** 2).sum(dim=-1).mean().item()) for r in out["residuals_per_level"]]
        base = e[0]
        return (e[0] - e[1]) / max(base, 1e-12)

    plain_drop_l0 = relative_drop_l0(plain)
    decorr_drop_l0 = relative_drop_l0(decorr)
    assert plain_drop_l0 > decorr_drop_l0 - 0.05, (
        f"expected decorr to be ≤ plain in level-0 drop; got plain={plain_drop_l0:.3f}, decorr={decorr_drop_l0:.3f}"
    )


def test_decorr_checkpoint_roundtrip():
    """``state_dict`` must round-trip ``assign`` and ``reconstruct``."""
    X = _make_anisotropic(n=200, d=6)
    model = RKMeansQuantizer(d=X.shape[1], D=3, K=8, decorrelate=True)
    fit_rkmeans(model, X, RKMeansTrainerConfig(seed=0, n_init=2, max_iter=50))
    z = torch.from_numpy(X)
    expected = model(z)

    sd = model.state_dict()
    model2 = RKMeansQuantizer(d=X.shape[1], D=3, K=8, decorrelate=True)
    model2.load_state_dict(sd)
    model2.mark_fitted()
    got = model2(z)

    assert torch.allclose(expected["z_q"], got["z_q"], atol=1e-6)
    assert torch.equal(expected["codes"], got["codes"])
