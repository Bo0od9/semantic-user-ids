"""Tests for the whitening transform and the whitened RQ-VAE wrapper."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from research.semantic_ids.preprocess import Whitening
from research.semantic_ids.scripts.eval_whitened_rqvae import _pack_outputs
from research.semantic_ids.whitened_model import WhitenedRQVAE
from src.rqvae.model import RQVAE




@pytest.mark.parametrize("mode", ["pca", "zca"])
def test_whitening_roundtrip(mode):
    rng = np.random.RandomState(0)
    cov = np.diag([100.0, 10.0, 1.0, 0.1])
    x = rng.multivariate_normal(mean=[1, -2, 3, 0.5], cov=cov, size=500).astype(np.float32)
    w = Whitening.fit(x, mode=mode)
    assert w.roundtrip_error(x) < 1e-4


@pytest.mark.parametrize("mode", ["pca", "zca"])
def test_whitening_equalises_variance(mode):
    rng = np.random.RandomState(1)
    x = rng.multivariate_normal(
        mean=[0, 0, 0],
        cov=np.diag([25.0, 1.0, 0.04]),
        size=2000,
    ).astype(np.float32)
    w = Whitening.fit(x, mode=mode, eps=1e-8)
    y = w.transform(x)
    y = y.astype(np.float64)
    yc = y - y.mean(axis=0, keepdims=True)
    cov = (yc.T @ yc) / (len(y) - 1)
    diag = np.diag(cov)
    off = cov - np.diag(diag)
    assert np.allclose(diag, 1.0, atol=5e-2), f"diag={diag}"
    assert np.abs(off).max() < 5e-2


def test_whitening_zca_is_symmetric():
    rng = np.random.RandomState(2)
    x = rng.randn(300, 6).astype(np.float32)
    w = Whitening.fit(x, mode="zca")
    assert np.allclose(w.A, w.A.T, atol=1e-10)
    assert np.allclose(w.A_inv, w.A_inv.T, atol=1e-10)


def test_whitening_save_load(tmp_path):
    rng = np.random.RandomState(3)
    x = rng.randn(100, 5).astype(np.float32)
    w = Whitening.fit(x, mode="zca")
    p = tmp_path / "t.npz"
    w.save(p)
    w2 = Whitening.load(p)
    assert w2.mode == "zca"
    assert w2.d == 5
    assert np.allclose(w.A, w2.A)
    assert np.allclose(w.A_inv, w2.A_inv)
    assert np.allclose(w.mean, w2.mean)
    assert np.allclose(w.transform(x), w2.transform(x), atol=1e-6)


def test_whitening_rejects_bad_inputs():
    with pytest.raises(ValueError):
        Whitening.fit(np.zeros((1, 4)))
    with pytest.raises(ValueError):
        Whitening.fit(np.zeros((10,)))
    with pytest.raises(ValueError):
        Whitening.fit(np.zeros((10, 4)), mode="bogus")  # type: ignore[arg-type]




def _synthetic_anisotropic(n: int = 400, d: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    scales = 10.0 ** np.linspace(2.0, -2.0, d)
    base = rng.randn(n, d).astype(np.float32) * scales.astype(np.float32)
    return base


def test_whitened_forward_shapes():
    torch.manual_seed(0)
    x = _synthetic_anisotropic(n=200, d=6, seed=0)
    w = Whitening.fit(x, mode="zca")
    inner = RQVAE(d=6, D=3, K=8, ema_decay=0.9)
    model = WhitenedRQVAE(inner=inner, whitening=w)
    model.init_kmeans(torch.from_numpy(x))
    z = torch.from_numpy(x[:32])
    out = model(z)
    assert out["z_q"].shape == (32, 6)
    assert out["codes"].shape == (32, 3)


def test_whitened_reconstruct_roundtrip():
    """reconstruct_input_space(encode(z)) ≈ inverse_whiten( inner(whiten(z)).z_q )."""
    torch.manual_seed(0)
    x = _synthetic_anisotropic(n=300, d=8, seed=0)
    w = Whitening.fit(x, mode="zca")
    inner = RQVAE(d=8, D=3, K=16, ema_decay=0.9)
    model = WhitenedRQVAE(inner=inner, whitening=w)
    model.init_kmeans(torch.from_numpy(x))
    for _ in range(5):
        model.update_codebooks(torch.from_numpy(x))

    z = torch.from_numpy(x[:50])
    with torch.no_grad():
        codes = model.encode(z)
        zq_via_reconstruct = model.reconstruct_input_space(codes)
        out = model(z)
        zq_via_forward = out["z_q"] @ model.A_inv_buf.T + model.mean_buf
    assert torch.allclose(zq_via_reconstruct, zq_via_forward, atol=1e-5)


def test_whitened_input_space_codebook_matrices_sums_correctly():
    """sum_d cb_input[d, codes[:, d]] == reconstruct_input_space(codes)."""
    torch.manual_seed(1)
    x = _synthetic_anisotropic(n=200, d=6, seed=1)
    w = Whitening.fit(x, mode="zca")
    inner = RQVAE(d=6, D=3, K=8, ema_decay=0.9)
    model = WhitenedRQVAE(inner=inner, whitening=w)
    model.init_kmeans(torch.from_numpy(x))
    for _ in range(3):
        model.update_codebooks(torch.from_numpy(x))

    z = torch.from_numpy(x[:40])
    with torch.no_grad():
        codes = model.encode(z)
        zq_reconstruct = model.reconstruct_input_space(codes)

        cbs_input = model.input_space_codebook_matrices(include_mean_on_level_0=True)
        B = codes.shape[0]
        zq_manual = torch.zeros(B, model.d, dtype=cbs_input.dtype)
        for d_lvl in range(model.D):
            zq_manual = zq_manual + cbs_input[d_lvl, codes[:, d_lvl]]

    assert torch.allclose(zq_reconstruct, zq_manual, atol=1e-5)


def test_whitened_save_load_compat(tmp_path):
    """Checkpoint roundtrip: save, load, codes are identical."""
    torch.manual_seed(2)
    x = _synthetic_anisotropic(n=400, d=8, seed=2)
    w = Whitening.fit(x, mode="zca")
    inner = RQVAE(d=8, D=3, K=16, ema_decay=0.9)
    model = WhitenedRQVAE(inner=inner, whitening=w)
    model.init_kmeans(torch.from_numpy(x))
    for _ in range(5):
        model.update_codebooks(torch.from_numpy(x))

    save_dir = tmp_path / "run"
    model.save(save_dir)
    assert (save_dir / "model_best.pth").exists()
    assert (save_dir / "transform.npz").exists()

    inner2 = RQVAE(d=8, D=3, K=16, ema_decay=0.9)
    w2 = Whitening.load(save_dir / "transform.npz")
    model2 = WhitenedRQVAE(inner=inner2, whitening=w2)
    state = torch.load(save_dir / "model_best.pth", weights_only=True)
    model2.load_state_dict(state["model_state_dict"])
    model2.eval()

    z = torch.from_numpy(x[:20])
    with torch.no_grad():
        c1 = model.encode(z)
        c2 = model2.encode(z)
        r1 = model.reconstruct_input_space(c1)
        r2 = model2.reconstruct_input_space(c2)
    assert torch.equal(c1, c2)
    assert torch.allclose(r1, r2, atol=1e-6)


def test_whitening_reduces_first_level_energy_share():
    """Practical invariant: whitening must reduce the first-level energy share."""
    torch.manual_seed(42)
    x = _synthetic_anisotropic(n=500, d=8, seed=42)

    base = RQVAE(d=8, D=4, K=16, ema_decay=0.9)
    base.init_kmeans(torch.from_numpy(x))
    for _ in range(20):
        base.update_codebooks(torch.from_numpy(x))
    with torch.no_grad():
        out_b = base(torch.from_numpy(x))
    energies_b = [(r ** 2).sum(dim=-1).mean().item() for r in out_b["residuals_per_level"]]
    base_drop_level_0 = (energies_b[0] - energies_b[1]) / max(energies_b[0], 1e-12)

    w = Whitening.fit(x, mode="zca")
    inner = RQVAE(d=8, D=4, K=16, ema_decay=0.9)
    model = WhitenedRQVAE(inner=inner, whitening=w)
    model.init_kmeans(torch.from_numpy(x))
    for _ in range(20):
        model.update_codebooks(torch.from_numpy(x))
    with torch.no_grad():
        out_w = model(torch.from_numpy(x))
    energies_w = [(r ** 2).sum(dim=-1).mean().item() for r in out_w["residuals_per_level"]]
    white_drop_level_0 = (energies_w[0] - energies_w[1]) / max(energies_w[0], 1e-12)

    assert base_drop_level_0 > 0.85, f"base drop={base_drop_level_0:.3f}"
    assert white_drop_level_0 < base_drop_level_0 - 0.1, (
        f"whitening не снизил долю: base={base_drop_level_0:.3f} white={white_drop_level_0:.3f}"
    )


def test_pack_outputs_input_space_residuals_are_consistent():
    """Regression: input-space residuals must not add +mu on every level."""
    torch.manual_seed(7)
    x = _synthetic_anisotropic(n=180, d=6, seed=7) + 3.0
    w = Whitening.fit(x, mode="zca")
    inner = RQVAE(d=6, D=3, K=8, ema_decay=0.9)
    model = WhitenedRQVAE(inner=inner, whitening=w)
    model.init_kmeans(torch.from_numpy(x))
    for _ in range(3):
        model.update_codebooks(torch.from_numpy(x))

    packed = _pack_outputs(model, x[:64], batch_size=32, device=torch.device("cpu"))
    z = packed["z_input"]
    z_q = packed["z_q_input"]
    residuals = packed["residuals_per_level_input"]

    assert np.allclose(residuals[0], z, atol=1e-6)
    assert np.allclose(residuals[-1], z - z_q, atol=1e-5)
