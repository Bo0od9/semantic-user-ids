from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.rqvae.codebook import VectorQuantizer
from src.rqvae.collate import collate_vectors
from src.rqvae.dataset import UserVectorDataset, load_user_vectors
from src.rqvae.extract import extract_and_save_codes, extract_codes
from src.rqvae.loss import compute_rqvae_metrics
from src.rqvae.model import RQVAE
from src.rqvae.trainer import RQVAETrainer, TrainerConfig


def test_rqvae_accepts_per_level_K_list():
    ks = [1024, 64, 64, 64]
    rqvae = RQVAE(d=8, D=4, K=ks, ema_decay=0.99)
    assert rqvae.Ks == ks
    assert rqvae.K == 1024
    assert len(rqvae.codebooks) == 4
    for d, k in enumerate(ks):
        assert rqvae.codebooks[d].codebook.shape == (k, 8), f"level {d}: K mismatch"

    z = torch.randn(32, 8)
    out = rqvae(z)
    assert out["codes"].shape == (32, 4)
    for d, k in enumerate(ks):
        assert out["codes"][:, d].min() >= 0
        assert out["codes"][:, d].max() < k, (
            f"level {d}: code {out['codes'][:, d].max()} ≥ K={k}"
        )


def test_rqvae_rejects_K_list_of_wrong_length():
    with pytest.raises(AssertionError, match="length"):
        RQVAE(d=8, D=4, K=[256, 256, 256])


def test_rqvae_symmetric_K_int_matches_K_list():
    """Same seed: ``K=64`` and ``K=[64, 64, 64, 64]`` produce identical models."""
    torch.manual_seed(0)
    a = RQVAE(d=8, D=4, K=64)
    torch.manual_seed(0)
    b = RQVAE(d=8, D=4, K=[64, 64, 64, 64])
    for cb_a, cb_b in zip(a.codebooks, b.codebooks):
        assert torch.allclose(cb_a.codebook, cb_b.codebook)




def _make_vq(K: int = 8, d: int = 4, ema_decay: float = 0.9) -> VectorQuantizer:
    torch.manual_seed(0)
    return VectorQuantizer(K=K, d=d, ema_decay=ema_decay, dead_code_threshold=1.0)


def test_vq_forward_shapes():
    vq = _make_vq(K=16, d=8)
    x = torch.randn(32, 8)
    quantized, codes = vq(x)
    assert quantized.shape == (32, 8)
    assert codes.shape == (32,)
    assert codes.dtype == torch.long
    assert int(codes.min()) >= 0 and int(codes.max()) < 16


def test_vq_assigns_nearest_codebook_entry():
    """When one code is clearly closer, the assigned index must be exactly that one."""
    vq = _make_vq(K=4, d=2)
    with torch.no_grad():
        vq.codebook.copy_(
            torch.tensor([[10.0, 10.0], [-10.0, -10.0], [10.0, -10.0], [-10.0, 10.0]])
        )
    x = torch.tensor([[9.0, 9.0], [-9.5, -9.0], [10.0, -9.0]])
    quantized, codes = vq(x)
    assert codes.tolist() == [0, 1, 2]
    assert torch.allclose(quantized[0], vq.codebook[0])
    assert torch.allclose(quantized[2], vq.codebook[2])


def test_vq_returns_codebook_rows_exactly():
    vq = _make_vq(K=8, d=4)
    x = torch.randn(10, 4)
    quantized, codes = vq(x)
    for i in range(10):
        assert torch.allclose(quantized[i], vq.codebook[codes[i]])


def test_vq_utilization_in_range():
    vq = _make_vq(K=16, d=4)
    assert 0.0 <= vq.utilization() <= 1.0


def test_vq_utilization_after_many_updates_matches_active_codes():
    """EMA cluster size above threshold iff code in use -> utilization reflects it."""
    vq = _make_vq(K=4, d=2, ema_decay=0.0)
    x = torch.tensor(
        [[10.0, 10.0]] * 50 + [[-10.0, -10.0]] * 50,
        dtype=torch.float32,
    )
    with torch.no_grad():
        vq.codebook.copy_(
            torch.tensor([[10.0, 10.0], [-10.0, -10.0], [0.0, 5.0], [0.0, -5.0]])
        )
        codes = vq._assign(x)
        vq.update_ema(x, codes)
    assert vq.utilization() == pytest.approx(0.5, abs=1e-6)


def test_vq_ema_update_moves_code_to_centroid():
    vq = _make_vq(K=2, d=2, ema_decay=0.0)
    with torch.no_grad():
        vq.codebook.copy_(torch.tensor([[0.0, 0.0], [100.0, 100.0]]))
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    codes = torch.zeros(3, dtype=torch.long)
    with torch.no_grad():
        vq.update_ema(x, codes)
    expected_centroid = x.mean(dim=0)
    assert torch.allclose(vq.codebook[0], expected_centroid, atol=1e-5)
    assert torch.isfinite(vq.codebook[1]).all()


def test_vq_dead_code_reset_replaces_unused():
    """Codes with ``ema_cluster_size`` below threshold must be reinitialised."""
    vq = _make_vq(K=4, d=2, ema_decay=0.99)
    with torch.no_grad():
        vq.ema_cluster_size.copy_(torch.tensor([0.0, 100.0, 0.0, 100.0]))
        vq.codebook.copy_(
            torch.tensor([[999.0, 999.0], [1.0, 1.0], [-999.0, -999.0], [2.0, 2.0]])
        )
    x = torch.randn(20, 2)
    torch.manual_seed(42)
    with torch.no_grad():
        n_reset = vq.reset_dead_codes(x)
    assert n_reset == 2
    for dead_idx in (0, 2):
        matches = [torch.allclose(vq.codebook[dead_idx], xi, atol=1e-6) for xi in x]
        assert any(matches), f"dead code {dead_idx} not replaced with a sample from x"
    assert torch.allclose(vq.codebook[1], torch.tensor([1.0, 1.0]))
    assert torch.allclose(vq.codebook[3], torch.tensor([2.0, 2.0]))


def test_vq_dead_code_reset_noop_when_all_alive():
    vq = _make_vq(K=4, d=2)
    with torch.no_grad():
        vq.ema_cluster_size.copy_(torch.full((4,), 100.0))
        original = vq.codebook.clone()
        n_reset = vq.reset_dead_codes(torch.randn(10, 2))
    assert n_reset == 0
    assert torch.allclose(vq.codebook, original)


def test_vq_kmeans_init_picks_varied_centroids():
    """After k-means init the centroids differ and stay close to batch points."""
    vq = _make_vq(K=3, d=2)
    torch.manual_seed(0)
    x = torch.cat(
        [
            torch.randn(100, 2) + torch.tensor([10.0, 10.0]),
            torch.randn(100, 2) + torch.tensor([-10.0, -10.0]),
            torch.randn(100, 2) + torch.tensor([10.0, -10.0]),
        ],
        dim=0,
    )
    with torch.no_grad():
        vq.init_kmeans(x, n_iters=15)
    for i in range(3):
        for j in range(i + 1, 3):
            assert not torch.allclose(vq.codebook[i], vq.codebook[j], atol=1.0)
    targets = torch.tensor([[10.0, 10.0], [-10.0, -10.0], [10.0, -10.0]])
    for k in range(3):
        distances = torch.norm(vq.codebook[k].unsqueeze(0) - targets, dim=-1)
        assert distances.min().item() < 2.0




def _make_rqvae(d: int = 8, D: int = 3, K: int = 16, ema_decay: float = 0.9) -> RQVAE:
    torch.manual_seed(0)
    return RQVAE(d=d, D=D, K=K, ema_decay=ema_decay, dead_code_threshold=1.0)


def test_rqvae_forward_output_structure():
    m = _make_rqvae(d=4, D=3, K=8)
    z = torch.randn(10, 4)
    out = m(z)
    assert set(out.keys()) == {
        "z_q",
        "codes",
        "quantized_per_level",
        "residuals_per_level",
    }
    assert out["z_q"].shape == (10, 4)
    assert out["codes"].shape == (10, 3)
    assert out["codes"].dtype == torch.long
    assert len(out["quantized_per_level"]) == 3
    assert (
        len(out["residuals_per_level"]) == 4
    )
    for q in out["quantized_per_level"]:
        assert q.shape == (10, 4)


def test_rqvae_codes_are_in_valid_range():
    m = _make_rqvae(d=4, D=3, K=8)
    z = torch.randn(32, 4)
    codes = m(z)["codes"]
    assert int(codes.min()) >= 0
    assert int(codes.max()) < 8


def test_rqvae_residual_shrinks_after_kmeans_fit():
    """After data-fitted k-means initialisation of codebooks the residual shrinks."""
    torch.manual_seed(0)
    m = _make_rqvae(d=6, D=4, K=16)
    z = torch.randn(128, 6)
    m.init_kmeans(z, n_iters=15)
    out = m(z)
    norms = [float(r.norm(dim=-1).mean()) for r in out["residuals_per_level"]]
    assert norms[-1] < norms[0], f"residual norm did not shrink across levels: {norms}"
    for i in range(len(norms) - 1):
        assert norms[i + 1] <= norms[i] + 0.1 * norms[0], (
            f"residual norm grew too much at level {i + 1}: {norms[i]} → {norms[i + 1]}"
        )


def test_rqvae_z_q_equals_sum_of_quantized_per_level():
    m = _make_rqvae(d=4, D=3, K=8)
    z = torch.randn(10, 4)
    out = m(z)
    q_sum = sum(out["quantized_per_level"])
    assert torch.allclose(out["z_q"], q_sum, atol=1e-6)


def test_rqvae_reconstruct_matches_forward():
    m = _make_rqvae(d=4, D=3, K=8)
    z = torch.randn(10, 4)
    out = m(z)
    recon = m.reconstruct(out["codes"])
    assert torch.allclose(recon, out["z_q"], atol=1e-6)


def test_rqvae_encode_returns_same_codes_as_forward():
    m = _make_rqvae(d=4, D=3, K=8)
    z = torch.randn(10, 4)
    codes_forward = m(z)["codes"]
    codes_encode = m.encode(z)
    assert torch.equal(codes_forward, codes_encode)


def test_rqvae_utilization_has_length_D():
    m = _make_rqvae(d=4, D=5, K=8)
    utils_list = m.utilization()
    assert len(utils_list) == 5
    for u in utils_list:
        assert 0.0 <= u <= 1.0


def test_rqvae_exact_match_when_codebook_contains_input():
    """If the first level contains the input vector and all later levels are zero, the reconstruction is exact."""
    m = _make_rqvae(d=3, D=2, K=4, ema_decay=0.9)
    target = torch.tensor([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
    with torch.no_grad():
        m.codebooks[0].codebook[0].copy_(target[0])
        m.codebooks[0].codebook[1].copy_(target[1])
        m.codebooks[0].codebook[2].copy_(torch.tensor([1000.0, 1000.0, 1000.0]))
        m.codebooks[0].codebook[3].copy_(torch.tensor([-1000.0, -1000.0, -1000.0]))
        m.codebooks[1].codebook.zero_()
    out = m(target)
    assert torch.allclose(out["z_q"], target, atol=1e-5)
    assert out["codes"][:, 0].tolist() == [0, 1]
    assert torch.allclose(
        out["residuals_per_level"][1], torch.zeros_like(target), atol=1e-5
    )


def test_rqvae_codebook_matrices_shape():
    m = _make_rqvae(d=5, D=3, K=16)
    mats = m.codebook_matrices()
    assert mats.shape == (3, 16, 5)


def test_rqvae_update_codebooks_does_not_affect_encode_output_format():
    m = _make_rqvae(d=4, D=3, K=8, ema_decay=0.9)
    z = torch.randn(32, 4)
    m.init_kmeans(z)
    for _ in range(3):
        m.update_codebooks(z)
    codes = m.encode(z)
    assert codes.shape == (32, 3)
    assert int(codes.min()) >= 0
    assert int(codes.max()) < 8


def test_rqvae_update_codebooks_uses_residuals_not_z():
    """The EMA update at level d must use the residual, not the original ``z``."""
    m = _make_rqvae(d=4, D=2, K=4, ema_decay=0.0)
    z = torch.randn(64, 4)
    m.init_kmeans(z)
    for _ in range(10):
        m.update_codebooks(z)
    cb0 = m.codebooks[0].codebook.clone()
    cb1 = m.codebooks[1].codebook.clone()
    assert cb1.norm(dim=-1).mean() < cb0.norm(dim=-1).mean() * 1.5 + 1e-6
    assert not torch.allclose(cb0, cb1, atol=1e-3)


def test_rqvae_init_kmeans_initialized_flag_set():
    m = _make_rqvae(d=4, D=3, K=8)
    z = torch.randn(100, 4)
    for vq in m.codebooks:
        assert not bool(vq._initialized.item())
    m.init_kmeans(z)
    for vq in m.codebooks:
        assert bool(vq._initialized.item())




def test_loss_zero_when_reconstruction_is_perfect():
    m = _make_rqvae(d=4, D=2, K=4)
    z = torch.randn(8, 4)
    out = m(z)
    fake = {
        "z_q": z.clone(),
        "quantized_per_level": out["quantized_per_level"],
        "residuals_per_level": out["residuals_per_level"],
    }
    metrics = compute_rqvae_metrics(z=z, **fake, commitment_cost=0.25)
    assert metrics["recon"].item() == pytest.approx(0.0, abs=1e-6)


def test_loss_components_are_non_negative():
    m = _make_rqvae(d=4, D=2, K=4)
    z = torch.randn(16, 4)
    out = m(z)
    metrics = compute_rqvae_metrics(
        z=z,
        z_q=out["z_q"],
        quantized_per_level=out["quantized_per_level"],
        residuals_per_level=out["residuals_per_level"],
        commitment_cost=0.25,
    )
    for key in ("recon", "commit", "codebook", "total"):
        assert metrics[key].item() >= -1e-8


def test_loss_has_per_level_errors():
    m = _make_rqvae(d=4, D=3, K=4)
    z = torch.randn(16, 4)
    out = m(z)
    metrics = compute_rqvae_metrics(
        z=z,
        z_q=out["z_q"],
        quantized_per_level=out["quantized_per_level"],
        residuals_per_level=out["residuals_per_level"],
        commitment_cost=0.25,
    )
    assert "per_level" in metrics
    assert len(metrics["per_level"]) == 3
    vals = [v.item() for v in metrics["per_level"]]
    for i in range(len(vals) - 1):
        assert vals[i + 1] <= vals[i] + 1e-6




def test_dataset_len_and_getitem():
    vecs = np.random.randn(5, 4).astype(np.float32)
    ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    ds = UserVectorDataset(vectors=vecs, user_ids=ids)
    assert len(ds) == 5
    sample = ds[2]
    assert sample["uid"] == 30
    np.testing.assert_allclose(sample["vec"], vecs[2])


def test_dataset_default_user_ids_are_range():
    vecs = np.random.randn(4, 3).astype(np.float32)
    ds = UserVectorDataset(vectors=vecs)
    ids_out = [ds[i]["uid"] for i in range(4)]
    assert ids_out == [0, 1, 2, 3]


def test_collate_vectors_shapes():
    samples = [
        {"vec": np.array([1.0, 2.0], dtype=np.float32), "uid": 7},
        {"vec": np.array([3.0, 4.0], dtype=np.float32), "uid": 8},
        {"vec": np.array([5.0, 6.0], dtype=np.float32), "uid": 9},
    ]
    batch = collate_vectors(samples)
    assert batch["vecs"].shape == (3, 2)
    assert batch["vecs"].dtype == torch.float32
    assert batch["uids"].tolist() == [7, 8, 9]


def test_load_user_vectors_reads_npy(tmp_path):
    vecs = np.random.randn(6, 4).astype(np.float32)
    ids = np.array([100, 200, 300, 400, 500, 600], dtype=np.int64)
    np.save(tmp_path / "train_vecs.npy", vecs)
    np.save(tmp_path / "train_user_ids.npy", ids)
    vecs_out, ids_out = load_user_vectors(
        tmp_path / "train_vecs.npy", tmp_path / "train_user_ids.npy"
    )
    np.testing.assert_allclose(vecs_out, vecs)
    np.testing.assert_array_equal(ids_out, ids)




def _synthetic_clustered_vectors(
    n: int = 512, d: int = 6, n_clusters: int = 8, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=5.0, size=(n_clusters, d))
    cluster_ids = rng.integers(0, n_clusters, size=n)
    vecs = centers[cluster_ids] + rng.normal(scale=0.1, size=(n, d))
    return vecs.astype(np.float32)


def test_trainer_runs_short(tmp_path):
    vecs = _synthetic_clustered_vectors(n=256, d=4, n_clusters=8)
    train_ds = UserVectorDataset(vectors=vecs)
    val_ds = UserVectorDataset(vectors=vecs[:64])
    train_loader = DataLoader(
        train_ds, batch_size=64, collate_fn=collate_vectors, shuffle=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=64, collate_fn=collate_vectors, shuffle=False
    )

    model = RQVAE(d=4, D=2, K=8, ema_decay=0.8, dead_code_threshold=0.5)
    trainer = RQVAETrainer(
        model=model,
        cfg=TrainerConfig(
            epochs=2, commitment_cost=0.25, kmeans_init=True, log_every=10
        ),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=val_loader)
    assert (tmp_path / "model_best.pth").exists()


def test_trainer_improves_reconstruction_on_clustered_data(tmp_path):
    """On synthetic clustered data the recon error after training is much smaller than before."""
    vecs = _synthetic_clustered_vectors(n=1024, d=6, n_clusters=16, seed=1)
    ds = UserVectorDataset(vectors=vecs)
    loader = DataLoader(ds, batch_size=128, collate_fn=collate_vectors, shuffle=True)

    model = RQVAE(d=6, D=2, K=16, ema_decay=0.5, dead_code_threshold=0.5)
    z = torch.from_numpy(vecs)
    with torch.no_grad():
        out_before = model(z)
        recon_before = ((out_before["z_q"] - z) ** 2).mean().item()

    trainer = RQVAETrainer(
        model=model,
        cfg=TrainerConfig(
            epochs=4, commitment_cost=0.0, kmeans_init=True, log_every=50
        ),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(loader, val_loader=None)

    with torch.no_grad():
        out_after = model(z)
        recon_after = ((out_after["z_q"] - z) ** 2).mean().item()

    assert recon_after < recon_before, (
        f"reconstruction did not improve: {recon_before:.4f} → {recon_after:.4f}"
    )


def test_trainer_checkpoint_contains_codebooks(tmp_path):
    vecs = _synthetic_clustered_vectors(n=128, d=4, n_clusters=4, seed=2)
    ds = UserVectorDataset(vectors=vecs)
    loader = DataLoader(ds, batch_size=32, collate_fn=collate_vectors, shuffle=True)

    model = RQVAE(d=4, D=2, K=4)
    trainer = RQVAETrainer(
        model=model,
        cfg=TrainerConfig(epochs=1, kmeans_init=True, log_every=100),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(
        loader,
        val_loader=ds and DataLoader(ds, batch_size=32, collate_fn=collate_vectors),
    )
    state = torch.load(
        tmp_path / "model_best.pth", map_location="cpu", weights_only=True
    )
    assert "model_state_dict" in state
    sd = state["model_state_dict"]
    keys = set(sd.keys())
    assert any("codebooks.0.codebook" in k for k in keys)
    assert any("codebooks.1.codebook" in k for k in keys)




def test_extract_codes_shape_and_range():
    model = _make_rqvae(d=4, D=3, K=16)
    vecs = np.random.randn(37, 4).astype(np.float32)
    codes = extract_codes(model, vecs, batch_size=16, device=torch.device("cpu"))
    assert codes.shape == (37, 3)
    assert codes.dtype == np.int64
    assert codes.min() >= 0
    assert codes.max() < 16


def test_extract_codes_matches_batched_forward():
    model = _make_rqvae(d=4, D=3, K=16)
    vecs = np.random.randn(50, 4).astype(np.float32)
    codes_batched = extract_codes(
        model, vecs, batch_size=16, device=torch.device("cpu")
    )
    with torch.no_grad():
        codes_full = model.encode(torch.from_numpy(vecs))
    np.testing.assert_array_equal(codes_batched, codes_full.numpy())


def test_extract_codes_restores_training_mode():
    model = _make_rqvae(d=4, D=3, K=8)
    model.train()
    assert model.training
    vecs = np.random.randn(10, 4).astype(np.float32)
    extract_codes(model, vecs, batch_size=5, device=torch.device("cpu"))
    assert model.training, "extract_codes should restore original training state"


def test_extract_and_save_codes_happy_path(tmp_path):
    model = _make_rqvae(d=4, D=3, K=8)
    vectors_dir = tmp_path / "vectors"
    vectors_dir.mkdir()
    out_dir = tmp_path / "codes"

    for split in ("train", "val", "test"):
        np.save(
            vectors_dir / f"{split}_vecs.npy",
            np.random.randn(7, 4).astype(np.float32),
        )
        np.save(
            vectors_dir / f"{split}_user_ids.npy",
            np.arange(7, dtype=np.int64) + (10 if split == "val" else 0),
        )

    extract_and_save_codes(
        model, vectors_dir, out_dir, batch_size=4, device=torch.device("cpu")
    )

    for split in ("train", "val", "test"):
        codes = np.load(out_dir / f"{split}_codes.npy")
        ids = np.load(out_dir / f"{split}_user_ids.npy")
        assert codes.shape == (7, 3)
        assert ids.shape == (7,)


def test_extract_and_save_codes_fails_on_missing_ids(tmp_path):
    """If vecs exist but user_ids do not — fail with an informative message."""
    model = _make_rqvae(d=4, D=3, K=8)
    vectors_dir = tmp_path / "vectors"
    vectors_dir.mkdir()
    out_dir = tmp_path / "codes"
    np.save(vectors_dir / "train_vecs.npy", np.random.randn(5, 4).astype(np.float32))

    with pytest.raises(FileNotFoundError, match="user_ids"):
        extract_and_save_codes(
            model, vectors_dir, out_dir, batch_size=4, device=torch.device("cpu")
        )


def test_extract_and_save_codes_skips_missing_split(tmp_path):
    """If vecs are missing for a split — skip without failing."""
    model = _make_rqvae(d=4, D=3, K=8)
    vectors_dir = tmp_path / "vectors"
    vectors_dir.mkdir()
    out_dir = tmp_path / "codes"
    np.save(vectors_dir / "train_vecs.npy", np.random.randn(5, 4).astype(np.float32))
    np.save(vectors_dir / "train_user_ids.npy", np.arange(5, dtype=np.int64))

    extract_and_save_codes(
        model, vectors_dir, out_dir, batch_size=4, device=torch.device("cpu")
    )
    assert (out_dir / "train_codes.npy").exists()
    assert not (out_dir / "val_codes.npy").exists()
    assert not (out_dir / "test_codes.npy").exists()


def test_init_kmeans_warns_when_batch_smaller_than_K():
    import warnings

    vq = VectorQuantizer(K=10, d=2)
    x = torch.randn(5, 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vq.init_kmeans(x)
    assert any("< K" in str(w.message) for w in caught), (
        f"expected warning about B < K, got: {[str(w.message) for w in caught]}"
    )
