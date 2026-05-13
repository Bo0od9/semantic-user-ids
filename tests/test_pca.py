from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.pca import fit_pca, load_pca, project, reconstruct, save_pca


def _make_synthetic(
    n: int = 500, d: int = 16, k_true: int = 4, noise: float = 0.01, seed: int = 0
) -> np.ndarray:
    """Rank-k_true matrix + isotropic noise. Clear PCA structure."""
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((k_true, d)).astype(np.float64)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    latent = rng.standard_normal((n, k_true)) * np.linspace(5, 1, k_true)
    signal = latent @ basis
    noise_mat = rng.standard_normal((n, d)) * noise
    return (signal + noise_mat).astype(np.float32)


def test_fit_shapes():
    X = _make_synthetic()
    res = fit_pca(X)
    assert res.mean.shape == (16,)
    assert res.components.shape == (16, 16)
    assert res.explained_variance.shape == (16,)
    assert res.explained_variance_ratio.shape == (16,)
    assert res.n_train == 500
    assert res.d_model == 16


def test_components_orthonormal():
    X = _make_synthetic()
    res = fit_pca(X)
    V = res.components.astype(np.float64)
    gram = V @ V.T
    np.testing.assert_allclose(gram, np.eye(16), atol=1e-5)


def test_explained_variance_sorted_desc():
    X = _make_synthetic()
    res = fit_pca(X)
    ev = res.explained_variance
    assert np.all(np.diff(ev) <= 1e-6)


def test_explained_variance_ratio_sums_to_one():
    X = _make_synthetic()
    res = fit_pca(X)
    assert pytest.approx(1.0, abs=1e-5) == float(res.explained_variance_ratio.sum())


def test_top_components_capture_signal():
    X = _make_synthetic(k_true=4, noise=0.001)
    res = fit_pca(X)
    cum = res.cumulative_variance()
    assert cum[3] > 0.99


def test_project_and_reconstruct_identity_at_full_k():
    X = _make_synthetic()
    res = fit_pca(X)
    proj = project(res, X)
    recon = reconstruct(res, proj)
    np.testing.assert_allclose(recon, X, atol=1e-3)


def test_reconstruction_mse_decreases_with_k():
    X = _make_synthetic(k_true=4, noise=0.02, n=800)
    res = fit_pca(X)
    proj = project(res, X)
    mses = []
    for k in range(1, res.n_components + 1):
        r = reconstruct(res, proj, k=k)
        mses.append(float(((X - r) ** 2).sum(axis=1).mean()))
    diffs = np.diff(mses)
    assert np.all(diffs <= 1e-5)


def test_project_rejects_wrong_dim():
    X = _make_synthetic()
    res = fit_pca(X)
    with pytest.raises(ValueError, match="expected"):
        project(res, np.random.randn(10, res.d_model + 1).astype(np.float32))


def test_project_rejects_bad_k():
    X = _make_synthetic()
    res = fit_pca(X)
    with pytest.raises(ValueError, match="k must be"):
        project(res, X, k=0)
    with pytest.raises(ValueError, match="k must be"):
        project(res, X, k=res.n_components + 1)


def test_fit_requires_two_rows():
    with pytest.raises(ValueError, match="at least 2"):
        fit_pca(np.zeros((1, 8), dtype=np.float32))


def test_fit_rejects_1d():
    with pytest.raises(ValueError, match="2D"):
        fit_pca(np.zeros(16, dtype=np.float32))


def test_fit_rejects_zero_variance():
    X = np.ones((50, 8), dtype=np.float32)
    with pytest.raises(RuntimeError, match="variance is zero"):
        fit_pca(X)


def test_save_and_load_roundtrip(tmp_path: Path):
    X = _make_synthetic(k_true=3, n=200, d=12)
    res = fit_pca(X)
    save_pca(res, tmp_path)
    loaded = load_pca(tmp_path)
    np.testing.assert_allclose(res.mean, loaded.mean)
    np.testing.assert_allclose(res.components, loaded.components)
    np.testing.assert_allclose(res.explained_variance, loaded.explained_variance)
    proj_orig = project(res, X)
    proj_loaded = project(loaded, X)
    np.testing.assert_allclose(proj_orig, proj_loaded)


def test_save_writes_pca_info_json(tmp_path: Path):
    X = _make_synthetic()
    res = fit_pca(X)
    save_pca(res, tmp_path)
    assert (tmp_path / "pca_info.json").exists()
    info = json.loads((tmp_path / "pca_info.json").read_text())
    assert info["d_model"] == 16
    assert info["n_components"] == 16
    assert "k_for_variance_05" in info
    assert info["k_for_variance_05"] <= info["k_for_variance_09"]


def test_components_for_variance():
    X = _make_synthetic(k_true=4, noise=0.001)
    res = fit_pca(X)
    k50 = res.components_for_variance(0.5)
    k90 = res.components_for_variance(0.9)
    k99 = res.components_for_variance(0.99)
    assert k50 <= k90 <= k99
    assert k99 <= 4


def test_fit_deterministic():
    """Same input → bit-identical components (sign-stabilised SVD)."""
    X = _make_synthetic(seed=7)
    res1 = fit_pca(X)
    res2 = fit_pca(X)
    np.testing.assert_array_equal(res1.components, res2.components)
    np.testing.assert_array_equal(res1.mean, res2.mean)
    np.testing.assert_array_equal(res1.explained_variance, res2.explained_variance)


def test_sign_stabilisation():
    """Each component's max-|value| element must be non-negative."""
    X = _make_synthetic()
    res = fit_pca(X)
    V = res.components
    max_abs_idx = np.argmax(np.abs(V), axis=1)
    max_abs_val = V[np.arange(V.shape[0]), max_abs_idx]
    non_zero = np.abs(V).sum(axis=1) > 0
    assert np.all(max_abs_val[non_zero] >= 0)


def test_load_preserves_n_train(tmp_path: Path):
    X = _make_synthetic(n=250, d=16)
    res = fit_pca(X)
    assert res.n_train == 250
    save_pca(res, tmp_path)
    loaded = load_pca(tmp_path)
    assert loaded.n_train == 250


def test_load_handles_missing_pca_info(tmp_path: Path):
    """Backwards-compat: if pca_info.json is missing, load still works."""
    X = _make_synthetic()
    res = fit_pca(X)
    save_pca(res, tmp_path)
    (tmp_path / "pca_info.json").unlink()
    loaded = load_pca(tmp_path)
    assert loaded.n_train == 0
    np.testing.assert_array_equal(loaded.components, res.components)


def test_reconstruction_formula_per_user_vs_per_element():
    """Invariant used by scripts/train_pca.py: sse_per_user = d_model * mse_per_element."""
    X = _make_synthetic(n=300, d=12, k_true=4)
    res = fit_pca(X)
    proj = project(res, X, k=5)
    recon = reconstruct(res, proj, k=5)
    diff_sq = ((X - recon) ** 2)
    sse_per_user = float(diff_sq.sum(axis=1).mean())
    mse_per_element = float(diff_sq.mean())
    assert abs(sse_per_user / X.shape[1] - mse_per_element) < 1e-6
