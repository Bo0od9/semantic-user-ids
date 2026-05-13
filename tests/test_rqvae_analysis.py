from __future__ import annotations

import numpy as np
import pytest
import torch

from src.rqvae.analysis import (
    code_collision_stats,
    level_contribution_stats,
    neighbor_overlap,
    prefix_stats,
    reconstruction_stats,
    run_model_on_vectors,
    seed_stability,
)
from src.rqvae.model import RQVAE




def test_reconstruction_perfect_is_one_and_zero():
    z = np.random.RandomState(0).randn(50, 8).astype(np.float32)
    stats = reconstruction_stats(z, z)
    assert stats["mean_cos_z_zq"] == pytest.approx(1.0, abs=1e-6)
    assert stats["median_cos_z_zq"] == pytest.approx(1.0, abs=1e-6)
    assert stats["mean_l2_z_zq"] == pytest.approx(0.0, abs=1e-6)
    assert stats["recon_mse"] == pytest.approx(0.0, abs=1e-6)


def test_reconstruction_stats_accepts_torch():
    z = torch.randn(20, 4)
    zq = z + 0.01
    stats = reconstruction_stats(z, zq)
    assert 0.9 < stats["mean_cos_z_zq"] < 1.0
    assert stats["recon_mse"] == pytest.approx(1e-4, abs=1e-6)




def test_neighbor_overlap_identity_is_one():
    rng = np.random.RandomState(0)
    z = rng.randn(30, 6).astype(np.float32)
    assert neighbor_overlap(z, z, k=5) == pytest.approx(1.0)
    assert neighbor_overlap(z, z, k=10) == pytest.approx(1.0)


def test_neighbor_overlap_orthogonal_is_low():
    """Two independent Gaussian spaces produce a random overlap of about ``k / (n - 1)``."""
    rng = np.random.RandomState(123)
    n = 60
    z_a = rng.randn(n, 16).astype(np.float32)
    z_b = rng.randn(n, 16).astype(np.float32)
    ov = neighbor_overlap(z_a, z_b, k=5)
    assert 0.0 <= ov < 0.3


def test_neighbor_overlap_scaled_is_one():
    """Proportional scaling preserves cosine — overlap must equal 1."""
    rng = np.random.RandomState(7)
    z = rng.randn(40, 8).astype(np.float32)
    assert neighbor_overlap(z, 3.0 * z, k=5) == pytest.approx(1.0)




def test_prefix_stats_known_groups():
    """A constructed example with known prefix groups."""
    codes = np.array(
        [
            [0, 0, 1],
            [0, 0, 2],
            [0, 1, 3],
            [1, 2, 4],
        ],
        dtype=np.int64,
    )
    p = prefix_stats(codes)
    assert len(p) == 3
    assert p[0]["k"] == 1
    assert p[0]["n_groups"] == 2
    assert p[0]["min_group_size"] == 1
    assert p[0]["max_group_size"] == 3
    assert p[0]["pct_singletons"] == pytest.approx(0.5)

    assert p[1]["n_groups"] == 3
    assert p[1]["pct_singletons"] == pytest.approx(2 / 3)

    assert p[2]["n_groups"] == 4
    assert p[2]["pct_singletons"] == pytest.approx(1.0)


def test_prefix_stats_D_clamp():
    codes = np.array([[0, 0], [1, 1]], dtype=np.int64)
    p = prefix_stats(codes, D=1)
    assert len(p) == 1
    assert p[0]["k"] == 1


def test_collision_stats_all_unique():
    codes = np.arange(12, dtype=np.int64).reshape(4, 3)
    c = code_collision_stats(codes)
    assert c["n_unique_full_codes"] == 4
    assert c["unique_ratio"] == pytest.approx(1.0)
    assert c["collision_rate"] == pytest.approx(0.0)


def test_collision_stats_all_collisions():
    codes = np.zeros((5, 3), dtype=np.int64)
    c = code_collision_stats(codes)
    assert c["n_unique_full_codes"] == 1
    assert c["collision_rate"] == pytest.approx(1.0)


def test_collision_stats_mixed():
    codes = np.array(
        [[0, 0], [0, 0], [0, 0], [1, 2], [3, 4]],
        dtype=np.int64,
    )
    c = code_collision_stats(codes)
    assert c["n_unique_full_codes"] == 3
    assert c["collision_rate"] == pytest.approx(3 / 5)




def test_level_residual_energy_monotone_on_trained_rqvae():
    """After training, residual energy must be non-increasing level over level."""
    torch.manual_seed(0)
    D = 3
    d = 8
    K = 16
    N = 300
    z = torch.randn(N, d)
    model = RQVAE(d=d, D=D, K=K, ema_decay=0.9, dead_code_threshold=1.0)
    model.init_kmeans(z)
    for _ in range(30):
        model.update_codebooks(z)

    with torch.no_grad():
        out = model(z)
    stats = level_contribution_stats(
        out["quantized_per_level"],
        out["residuals_per_level"],
        z,
    )
    energies = stats["residual_energy_after_level"]
    assert len(energies) == D + 1
    for a, b in zip(energies[:-1], energies[1:]):
        assert b <= a + 1e-6, f"residual energy grew: {a} -> {b}"
    assert stats["energy_captured_ratio"] > 0.0


def test_level_contribution_dimensions():
    torch.manual_seed(1)
    D = 2
    d = 4
    model = RQVAE(d=d, D=D, K=8, ema_decay=0.9)
    z = torch.randn(50, d)
    model.init_kmeans(z)
    with torch.no_grad():
        out = model(z)
    stats = level_contribution_stats(
        out["quantized_per_level"], out["residuals_per_level"], z
    )
    assert len(stats["per_level_mean_norm"]) == D
    assert len(stats["per_level_mean_sqnorm"]) == D
    assert len(stats["residual_energy_after_level"]) == D + 1
    assert len(stats["relative_drop_per_level"]) == D




def test_reconstruct_equals_manual_codebook_sum():
    torch.manual_seed(2)
    D = 4
    d = 5
    K = 8
    model = RQVAE(d=d, D=D, K=K, ema_decay=0.9)
    z = torch.randn(40, d)
    model.init_kmeans(z)
    for _ in range(5):
        model.update_codebooks(z)

    with torch.no_grad():
        out = model(z)
        zq_via_reconstruct = model.reconstruct(out["codes"])
        manual = torch.zeros_like(zq_via_reconstruct)
        for lvl, vq in enumerate(model.codebooks):
            manual = manual + vq.codebook[out["codes"][:, lvl]]
    assert torch.allclose(zq_via_reconstruct, manual, atol=1e-6)
    assert torch.allclose(out["z_q"], zq_via_reconstruct, atol=1e-6)


def test_run_model_on_vectors_matches_forward():
    torch.manual_seed(3)
    D = 2
    d = 4
    model = RQVAE(d=d, D=D, K=8, ema_decay=0.9)
    vecs = np.random.RandomState(0).randn(37, d).astype(np.float32)
    model.init_kmeans(torch.from_numpy(vecs))
    for _ in range(3):
        model.update_codebooks(torch.from_numpy(vecs))

    packed = run_model_on_vectors(model, vecs, batch_size=16, device="cpu")
    with torch.no_grad():
        out = model(torch.from_numpy(vecs))

    assert np.allclose(packed["z_q"], out["z_q"].numpy(), atol=1e-6)
    assert np.array_equal(packed["codes"], out["codes"].numpy())
    assert len(packed["quantized_per_level"]) == D
    assert len(packed["residuals_per_level"]) == D + 1




def test_seed_stability_identical_is_one():
    codes = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    stab = seed_stability(
        codes_by_seed={42: codes.copy(), 43: codes.copy()},
    )
    assert stab["full_code_match_rate"] == pytest.approx(1.0)
    assert all(x == pytest.approx(1.0) for x in stab["per_level_match_rate"])


def test_seed_stability_all_different():
    a = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
    b = np.array([[2, 2, 2], [3, 3, 3]], dtype=np.int64)
    stab = seed_stability({42: a, 43: b})
    assert stab["full_code_match_rate"] == pytest.approx(0.0)
    assert all(x == pytest.approx(0.0) for x in stab["per_level_match_rate"])


def test_seed_stability_partial_match():
    a = np.array([[1, 1], [2, 2]], dtype=np.int64)
    b = np.array([[1, 9], [8, 2]], dtype=np.int64)
    stab = seed_stability({42: a, 43: b})
    assert stab["per_level_match_rate"][0] == pytest.approx(0.5)
    assert stab["per_level_match_rate"][1] == pytest.approx(0.5)
    assert stab["full_code_match_rate"] == pytest.approx(0.0)


def test_seed_stability_cos_zq():
    zq = np.random.RandomState(0).randn(30, 8).astype(np.float32)
    stab = seed_stability(
        codes_by_seed={42: np.zeros((30, 2), dtype=np.int64), 43: np.zeros((30, 2), dtype=np.int64)},
        zq_by_seed={42: zq, 43: zq},
    )
    assert stab["mean_cos_zq"] == pytest.approx(1.0, abs=1e-5)
    assert stab["mean_cos_zq_by_pair"][0]["seed_a"] == 42
    assert stab["mean_cos_zq_by_pair"][0]["seed_b"] == 43


def test_seed_stability_aligns_by_user_ids():
    """Row order differs across seeds — alignment via user_ids must work."""
    codes_42 = np.array([[1, 1], [2, 2], [3, 3]], dtype=np.int64)
    uids_42 = np.array([10, 20, 30], dtype=np.int64)
    codes_43 = np.array([[3, 3], [2, 2], [1, 1]], dtype=np.int64)
    uids_43 = np.array([30, 20, 10], dtype=np.int64)

    stab = seed_stability(
        codes_by_seed={42: codes_42, 43: codes_43},
        user_ids_by_seed={42: uids_42, 43: uids_43},
    )
    assert stab["full_code_match_rate"] == pytest.approx(1.0)
    assert stab["n_users_common"] == 3
