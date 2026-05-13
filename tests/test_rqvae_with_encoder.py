from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.rqvae.collate import collate_vectors
from src.rqvae.dataset import UserVectorDataset
from src.rqvae.loss import compute_rqvae_with_encoder_loss
from src.rqvae.model_with_encoder import MLP, RQVAEWithEncoder
from src.rqvae.trainer_with_encoder import (
    EncoderTrainerConfig,
    RQVAEWithEncoderTrainer,
)




def test_mlp_forward_shape():
    mlp = MLP(in_dim=10, out_dim=5, hidden_dims=[20, 15])
    x = torch.randn(8, 10)
    y = mlp(x)
    assert y.shape == (8, 5)


def test_mlp_no_hidden_is_pure_linear():
    """If ``hidden_dims=[]`` — MLP reduces to a single ``nn.Linear``."""
    mlp = MLP(in_dim=10, out_dim=5, hidden_dims=[])
    x = torch.randn(3, 10)
    y = mlp(x)
    assert y.shape == (3, 5)
    linears = [m for m in mlp.net if isinstance(m, nn.Linear)]
    assert len(linears) == 1
    activations = [m for m in mlp.net if not isinstance(m, nn.Linear)]
    assert activations == []


def test_mlp_has_trainable_parameters():
    mlp = MLP(in_dim=10, out_dim=5, hidden_dims=[20])
    params = list(mlp.parameters())
    assert len(params) >= 2


def test_mlp_dropout_disabled_in_eval():
    mlp = MLP(in_dim=10, out_dim=10, hidden_dims=[20, 20], dropout=0.5)
    x = torch.ones(8, 10)
    mlp.eval()
    y1 = mlp(x)
    y2 = mlp(x)
    assert torch.allclose(y1, y2), "dropout must be deterministic in eval mode"


def test_mlp_dropout_active_in_train():
    mlp = MLP(in_dim=10, out_dim=10, hidden_dims=[20, 20], dropout=0.5)
    x = torch.ones(8, 10)
    mlp.train()
    torch.manual_seed(0)
    y1 = mlp(x)
    torch.manual_seed(1)
    y2 = mlp(x)
    assert not torch.allclose(y1, y2), "dropout should randomize outputs in train mode"


def test_mlp_gelu_activation_is_used_by_default():
    mlp = MLP(in_dim=4, out_dim=4, hidden_dims=[8])
    acts = [m for m in mlp.net if isinstance(m, nn.GELU)]
    assert len(acts) == 1


def test_mlp_relu_when_requested():
    mlp = MLP(in_dim=4, out_dim=4, hidden_dims=[8], activation="relu")
    acts = [m for m in mlp.net if isinstance(m, nn.ReLU)]
    assert len(acts) == 1




def _make_with_encoder(
    d_in: int = 16,
    d_latent: int = 8,
    D: int = 3,
    K: int = 8,
    ema_decay: float = 0.9,
    dead_code_threshold: float = 1.0,
) -> RQVAEWithEncoder:
    torch.manual_seed(0)
    return RQVAEWithEncoder(
        d_in=d_in,
        d_latent=d_latent,
        D=D,
        K=K,
        encoder_hidden_dims=[12],
        decoder_hidden_dims=[12],
        ema_decay=ema_decay,
        dead_code_threshold=dead_code_threshold,
    )


def test_with_encoder_forward_output_structure():
    m = _make_with_encoder(d_in=16, d_latent=8, D=3, K=8)
    z = torch.randn(5, 16)
    out = m(z)
    expected_keys = {
        "z_hat",
        "codes",
        "z_q_latent",
        "z_q_latent_st",
        "e",
        "quantized_per_level",
        "residuals_per_level",
    }
    assert set(out.keys()) == expected_keys
    assert out["z_hat"].shape == (5, 16)
    assert out["codes"].shape == (5, 3)
    assert out["codes"].dtype == torch.long
    assert out["z_q_latent"].shape == (5, 8)
    assert out["z_q_latent_st"].shape == (5, 8)
    assert out["e"].shape == (5, 8)
    assert len(out["quantized_per_level"]) == 3
    assert len(out["residuals_per_level"]) == 4


def test_with_encoder_codes_in_valid_range():
    m = _make_with_encoder(K=8)
    z = torch.randn(10, 16)
    codes = m.encode(z)
    assert int(codes.min()) >= 0
    assert int(codes.max()) < 8


def test_with_encoder_encode_matches_forward():
    m = _make_with_encoder()
    m.eval()
    z = torch.randn(7, 16)
    codes_enc = m.encode(z)
    codes_fwd = m(z)["codes"]
    assert torch.equal(codes_enc, codes_fwd)


def test_with_encoder_reconstruct_matches_forward_in_eval():
    """In eval mode (no dropout) ``reconstruct(codes) == z_hat``."""
    m = _make_with_encoder()
    m.eval()
    z = torch.randn(5, 16)
    out = m(z)
    recon = m.reconstruct(out["codes"])
    assert torch.allclose(out["z_hat"], recon, atol=1e-5)


def test_with_encoder_straight_through_identity_on_forward():
    """On forward ``z_q_latent_st == z_q_latent`` (the ST effect is visible only in backward)."""
    m = _make_with_encoder()
    m.eval()
    z = torch.randn(5, 16)
    out = m(z)
    assert torch.allclose(out["z_q_latent_st"], out["z_q_latent"], atol=1e-6)


def test_with_encoder_encoder_and_decoder_have_params():
    m = _make_with_encoder()
    enc_params = list(m.encoder.parameters())
    dec_params = list(m.decoder.parameters())
    assert len(enc_params) > 0
    assert len(dec_params) > 0
    for p in enc_params + dec_params:
        assert p.requires_grad


def test_with_encoder_codebook_is_buffer_not_parameter():
    """``VectorQuantizer`` codebook is a buffer; it is not present in ``parameters()``."""
    m = _make_with_encoder()
    param_names = {n for n, _ in m.named_parameters()}
    buffer_names = {n for n, _ in m.named_buffers()}
    assert any("codebook" in n for n in buffer_names)
    assert not any(n.endswith(".codebook") for n in param_names)


def test_with_encoder_straight_through_flows_gradient_to_encoder():
    """Recon -> ``z_hat`` -> ``decoder(z_q_st = e + sg[z_q - e])`` -> encoder. ST passes the gradient through."""
    m = _make_with_encoder()
    z = torch.randn(5, 16)
    out = m(z)
    recon = ((z - out["z_hat"]) ** 2).mean()
    recon.backward()
    for p in m.encoder.parameters():
        assert p.grad is not None
        assert p.grad.abs().sum().item() > 0, (
            "encoder did not receive gradient through ST"
        )
    for p in m.decoder.parameters():
        assert p.grad is not None
        assert p.grad.abs().sum().item() > 0


def test_with_encoder_commitment_only_updates_encoder():
    """``commit = ||e - sg[z_q]||^2``: gradient only in the encoder, not in the decoder."""
    m = _make_with_encoder()
    z = torch.randn(5, 16)
    out = m(z)
    commit = ((out["e"] - out["z_q_latent"].detach()) ** 2).mean()
    commit.backward()
    for p in m.encoder.parameters():
        assert p.grad is not None
        assert p.grad.abs().sum().item() > 0
    for p in m.decoder.parameters():
        assert p.grad is None or p.grad.abs().sum().item() == 0


def test_with_encoder_init_kmeans_sets_flag_on_all_levels():
    m = _make_with_encoder(D=3)
    z = torch.randn(50, 16)
    for vq in m.rq._vqs():
        assert not bool(vq._initialized.item())
    m.init_kmeans(z)
    for vq in m.rq._vqs():
        assert bool(vq._initialized.item())


def test_with_encoder_update_codebooks_changes_codebooks():
    """EMA on different batches moves the codebook."""
    torch.manual_seed(123)
    m = _make_with_encoder(d_in=16, d_latent=8, D=2, K=4, ema_decay=0.5)
    z_init = torch.randn(64, 16)
    m.init_kmeans(z_init)
    before = m.rq.codebooks[0].codebook.clone()
    for _ in range(5):
        z_fresh = torch.randn(64, 16)
        m.update_codebooks(z_fresh, reset_dead_codes=False)
    after = m.rq.codebooks[0].codebook
    assert not torch.allclose(before, after, atol=1e-4)


def test_with_encoder_utilization_has_length_D():
    m = _make_with_encoder(D=4)
    utils = m.utilization()
    assert len(utils) == 4
    for u in utils:
        assert 0.0 <= u <= 1.0


def test_with_encoder_codebook_matrices_shape():
    m = _make_with_encoder(d_latent=8, D=3, K=16)
    mats = m.codebook_matrices()
    assert mats.shape == (3, 16, 8)


def test_with_encoder_reconstruct_uses_decoder():
    """``reconstruct(codes) = decoder(sum codebook[c_d])`` — not just a sum of codes."""
    m = _make_with_encoder(d_in=16, d_latent=8, D=2, K=4)
    m.eval()
    codes = torch.zeros(3, 2, dtype=torch.long)
    recon = m.reconstruct(codes)
    assert recon.shape == (3, 16)
    sum_codes_latent = m.rq.reconstruct(codes)
    assert sum_codes_latent.shape == (3, 8)
    codes2 = torch.ones(3, 2, dtype=torch.long)
    recon2 = m.reconstruct(codes2)
    assert not torch.allclose(recon, recon2, atol=1e-3), (
        "reconstruct must vary with codes"
    )




def test_loss_recon_zero_on_perfect_reconstruction():
    m = _make_with_encoder()
    z = torch.randn(5, 16)
    out = m(z)
    loss = compute_rqvae_with_encoder_loss(
        z=z,
        z_hat=z.clone(),
        quantized_per_level=out["quantized_per_level"],
        residuals_per_level=out["residuals_per_level"],
        commitment_cost=0.25,
    )
    assert loss["recon"].item() == pytest.approx(0.0, abs=1e-6)


def test_loss_commitment_zero_when_each_residual_matches_its_code():
    """``commit = sum_d ||r_d - sg[q_d]||^2`` — vanishes when every level matches."""
    m = _make_with_encoder(D=2)
    z = torch.randn(5, 16)
    out = m(z)
    pre_residuals = list(out["residuals_per_level"][:-1])
    fake_q = [r.clone() for r in pre_residuals]
    fake_residuals = pre_residuals + [torch.zeros_like(pre_residuals[0])]
    loss = compute_rqvae_with_encoder_loss(
        z=z,
        z_hat=out["z_hat"],
        quantized_per_level=fake_q,
        residuals_per_level=fake_residuals,
        commitment_cost=0.25,
    )
    assert loss["commit"].item() == pytest.approx(0.0, abs=1e-6)


def test_loss_commitment_is_per_level_sum():
    """Regression: commit is a per-level sum, not the aggregate ``||e - z_q||^2``."""
    m = _make_with_encoder(D=3)
    z = torch.randn(16, 16)
    out = m(z)
    loss = compute_rqvae_with_encoder_loss(
        z=z,
        z_hat=out["z_hat"],
        quantized_per_level=out["quantized_per_level"],
        residuals_per_level=out["residuals_per_level"],
        commitment_cost=0.25,
    )
    expected_commit = sum(
        ((r - q.detach()) ** 2).mean()
        for r, q in zip(
            out["residuals_per_level"][:-1],
            out["quantized_per_level"],
            strict=True,
        )
    )
    assert torch.allclose(loss["commit"], expected_commit, atol=1e-6)
    aggregate = ((out["e"] - out["z_q_latent"].detach()) ** 2).mean()
    assert loss["commit"].item() > aggregate.item() - 1e-6


def test_loss_total_is_weighted_sum():
    m = _make_with_encoder()
    z = torch.randn(5, 16)
    out = m(z)
    beta = 0.3
    loss = compute_rqvae_with_encoder_loss(
        z=z,
        z_hat=out["z_hat"],
        quantized_per_level=out["quantized_per_level"],
        residuals_per_level=out["residuals_per_level"],
        commitment_cost=beta,
    )
    expected = loss["recon"] + beta * loss["commit"]
    assert torch.allclose(loss["total"], expected, atol=1e-6)


def test_loss_components_non_negative_and_per_level_non_increasing():
    m = _make_with_encoder(D=3)
    z = torch.randn(16, 16)
    out = m(z)
    loss = compute_rqvae_with_encoder_loss(
        z=z,
        z_hat=out["z_hat"],
        quantized_per_level=out["quantized_per_level"],
        residuals_per_level=out["residuals_per_level"],
        commitment_cost=0.25,
    )
    for key in ("recon", "commit", "codebook_mirror", "total"):
        assert loss[key].item() >= -1e-8
    vals = [v.item() for v in loss["per_level"]]
    for i in range(len(vals) - 1):
        assert vals[i + 1] <= vals[i] + 1e-6


def test_loss_commitment_does_not_leak_grad_into_codebook():
    """``commit`` uses ``q.detach()`` at every level -> no gradient into the codebook buffer."""
    m = _make_with_encoder()
    z = torch.randn(5, 16)
    out = m(z)
    loss = compute_rqvae_with_encoder_loss(
        z=z,
        z_hat=out["z_hat"],
        quantized_per_level=out["quantized_per_level"],
        residuals_per_level=out["residuals_per_level"],
        commitment_cost=0.25,
    )
    loss["commit"].backward()
    for vq in m.rq._vqs():
        for _, buf in vq.named_buffers():
            assert buf.grad is None


def test_loss_end_to_end_backward_reduces_total():
    """Full SGD loop on simple data — total loss must decrease."""
    torch.manual_seed(42)
    m = _make_with_encoder(d_in=16, d_latent=8, D=2, K=8)
    z = torch.randn(64, 16) * 0.1 + torch.tensor([1.0] * 16)
    m.init_kmeans(z)

    optimizer = torch.optim.Adam(
        list(m.encoder.parameters()) + list(m.decoder.parameters()),
        lr=1e-2,
    )
    losses = []
    for _ in range(40):
        out = m(z)
        loss = compute_rqvae_with_encoder_loss(
            z=z,
            z_hat=out["z_hat"],
            quantized_per_level=out["quantized_per_level"],
            residuals_per_level=out["residuals_per_level"],
            commitment_cost=0.25,
        )
        optimizer.zero_grad()
        loss["total"].backward()
        optimizer.step()
        m.update_codebooks(z, reset_dead_codes=False)
        losses.append(loss["total"].item())
    assert losses[-1] < losses[0], (
        f"end-to-end training did not reduce loss: {losses[0]:.4f} → {losses[-1]:.4f}"
    )




def _synthetic_clustered_vectors(
    n: int = 512, d: int = 6, n_clusters: int = 8, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=5.0, size=(n_clusters, d))
    cluster_ids = rng.integers(0, n_clusters, size=n)
    vecs = centers[cluster_ids] + rng.normal(scale=0.1, size=(n, d))
    return vecs.astype(np.float32)


def _make_loaders(vecs: np.ndarray, batch_size: int = 64):
    ds = UserVectorDataset(vectors=vecs)
    loader = DataLoader(
        ds, batch_size=batch_size, collate_fn=collate_vectors, shuffle=True
    )
    val_ds = UserVectorDataset(vectors=vecs[:64])
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, collate_fn=collate_vectors, shuffle=False
    )
    return loader, val_loader


def test_encoder_trainer_runs_short(tmp_path):
    vecs = _synthetic_clustered_vectors(n=256, d=8, n_clusters=8)
    train_loader, val_loader = _make_loaders(vecs, batch_size=64)

    model = RQVAEWithEncoder(
        d_in=8,
        d_latent=4,
        D=2,
        K=8,
        encoder_hidden_dims=[12],
        decoder_hidden_dims=[12],
        ema_decay=0.8,
        dead_code_threshold=0.5,
    )
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(
            epochs=2,
            lr=1e-3,
            log_every=10,
            kmeans_init=True,
            commitment_cost=0.25,
        ),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=val_loader)
    assert (tmp_path / "model_best.pth").exists()


def test_encoder_trainer_improves_reconstruction(tmp_path):
    torch.manual_seed(1)
    vecs = _synthetic_clustered_vectors(n=1024, d=6, n_clusters=16, seed=1)
    train_loader, _ = _make_loaders(vecs, batch_size=128)

    model = RQVAEWithEncoder(
        d_in=6,
        d_latent=4,
        D=2,
        K=16,
        encoder_hidden_dims=[16],
        decoder_hidden_dims=[16],
        ema_decay=0.5,
        dead_code_threshold=0.5,
    )
    z = torch.from_numpy(vecs)
    with torch.no_grad():
        recon_before = ((model(z)["z_hat"] - z) ** 2).mean().item()

    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(
            epochs=5,
            lr=5e-3,
            log_every=50,
            kmeans_init=True,
            commitment_cost=0.25,
        ),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=None)

    with torch.no_grad():
        recon_after = ((model(z)["z_hat"] - z) ** 2).mean().item()

    assert recon_after < recon_before, (
        f"reconstruction did not improve: {recon_before:.4f} → {recon_after:.4f}"
    )


def test_encoder_trainer_checkpoint_has_optimizer_state(tmp_path):
    vecs = _synthetic_clustered_vectors(n=128, d=4, n_clusters=4, seed=2)
    train_loader, val_loader = _make_loaders(vecs, batch_size=32)

    model = RQVAEWithEncoder(
        d_in=4,
        d_latent=2,
        D=2,
        K=4,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
    )
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(epochs=1, log_every=100, kmeans_init=True),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=val_loader)

    state = torch.load(
        tmp_path / "model_best.pth", map_location="cpu", weights_only=True
    )
    assert "model_state_dict" in state
    assert "optimizer_state_dict" in state
    opt_state = state["optimizer_state_dict"]
    assert "param_groups" in opt_state
    assert len(opt_state["param_groups"][0]["params"]) > 0


def test_encoder_trainer_without_val_saves_final_state(tmp_path):
    """Without a val loader the last state is saved as ``model_best.pth``."""
    vecs = _synthetic_clustered_vectors(n=64, d=4, n_clusters=4, seed=3)
    train_loader, _ = _make_loaders(vecs, batch_size=32)

    model = RQVAEWithEncoder(
        d_in=4,
        d_latent=2,
        D=2,
        K=4,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
    )
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(epochs=1, log_every=100, kmeans_init=True),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=None)
    assert (tmp_path / "model_best.pth").exists()


def test_encoder_trainer_updates_encoder_decoder_params(tmp_path):
    """SGD must move the encoder and decoder parameters."""
    torch.manual_seed(42)
    vecs = _synthetic_clustered_vectors(n=256, d=6, n_clusters=8, seed=4)
    train_loader, _ = _make_loaders(vecs, batch_size=64)

    model = RQVAEWithEncoder(
        d_in=6,
        d_latent=4,
        D=2,
        K=8,
        encoder_hidden_dims=[10],
        decoder_hidden_dims=[10],
    )
    enc_before = [p.detach().clone() for p in model.encoder.parameters()]
    dec_before = [p.detach().clone() for p in model.decoder.parameters()]

    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(epochs=1, lr=1e-2, log_every=100, kmeans_init=True),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=None)

    enc_after = list(model.encoder.parameters())
    dec_after = list(model.decoder.parameters())
    assert any(
        not torch.allclose(a, b) for a, b in zip(enc_before, enc_after, strict=True)
    ), "encoder parameters did not change"
    assert any(
        not torch.allclose(a, b) for a, b in zip(dec_before, dec_after, strict=True)
    ), "decoder parameters did not change"


def test_encoder_trainer_updates_codebooks_via_ema(tmp_path):
    """EMA must move the codebooks alongside SGD on encoder and decoder."""
    torch.manual_seed(7)
    vecs = _synthetic_clustered_vectors(n=256, d=6, n_clusters=8, seed=5)
    train_loader, _ = _make_loaders(vecs, batch_size=64)

    model = RQVAEWithEncoder(
        d_in=6,
        d_latent=4,
        D=2,
        K=4,
        encoder_hidden_dims=[10],
        decoder_hidden_dims=[10],
        ema_decay=0.5,
        dead_code_threshold=0.5,
    )
    cb_before = model.rq.codebooks[0].codebook.detach().clone()
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(epochs=1, lr=1e-3, log_every=100, kmeans_init=True),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=None)
    cb_after = model.rq.codebooks[0].codebook
    assert not torch.allclose(cb_before, cb_after, atol=1e-4), (
        "codebook of level 0 did not move under EMA update during training"
    )


def test_encoder_trainer_grad_clip_does_not_break_training(tmp_path):
    """With ``grad_clip_norm`` enabled the trainer completes a few steps."""
    vecs = _synthetic_clustered_vectors(n=64, d=4, n_clusters=4, seed=6)
    train_loader, _ = _make_loaders(vecs, batch_size=32)

    model = RQVAEWithEncoder(
        d_in=4,
        d_latent=2,
        D=2,
        K=4,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
    )
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(
            epochs=1,
            lr=1e-2,
            grad_clip_norm=0.5,
            log_every=100,
            kmeans_init=True,
        ),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=None)
    assert (tmp_path / "model_best.pth").exists()


def test_encoder_trainer_model_in_train_mode_after_fit_with_val(tmp_path):
    """Regression: ``_run_val`` used to switch to eval and not return to train."""
    vecs = _synthetic_clustered_vectors(n=128, d=4, n_clusters=4, seed=10)
    train_loader, val_loader = _make_loaders(vecs, batch_size=32)

    model = RQVAEWithEncoder(
        d_in=4,
        d_latent=2,
        D=2,
        K=4,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
    )
    model.train()
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(epochs=1, log_every=100, kmeans_init=True),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=val_loader)
    assert model.training, "fit() must leave the model in training mode"


def test_encoder_trainer_zero_epochs_still_creates_checkpoint(tmp_path):
    """Regression: with ``epochs=0`` the assert on ``model_best.pth`` must not fail."""
    vecs = _synthetic_clustered_vectors(n=64, d=4, n_clusters=4, seed=11)
    train_loader, _ = _make_loaders(vecs, batch_size=32)

    model = RQVAEWithEncoder(
        d_in=4,
        d_latent=2,
        D=2,
        K=4,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
    )
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(epochs=0, log_every=100, kmeans_init=True),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=None)
    assert (tmp_path / "model_best.pth").exists()


def test_encoder_trainer_second_fit_preserves_kmeans_init(tmp_path):
    """Regression: a second ``fit()`` must not re-run k-means init."""
    torch.manual_seed(99)
    vecs = _synthetic_clustered_vectors(n=256, d=4, n_clusters=4, seed=12)
    train_loader, _ = _make_loaders(vecs, batch_size=64)

    model = RQVAEWithEncoder(
        d_in=4,
        d_latent=2,
        D=2,
        K=4,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
        ema_decay=0.5,
    )
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(epochs=1, lr=1e-2, log_every=100, kmeans_init=True),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=None)
    cb_after_first = model.rq.codebooks[0].codebook.detach().clone()

    trainer.fit(train_loader, val_loader=None)
    cb_after_second = model.rq.codebooks[0].codebook
    delta = (cb_after_second - cb_after_first).norm().item()
    scale = cb_after_first.norm().item()
    assert delta < 0.5 * scale, (
        f"codebook shifted too much ({delta:.3f} vs scale {scale:.3f}) — "
        f"likely re-inited by k-means on second fit()"
    )


def test_encoder_trainer_second_fit_resets_no_improve_count(tmp_path):
    """Regression: a second ``fit()`` must not early-stop immediately due to stale counters."""
    vecs = _synthetic_clustered_vectors(n=128, d=4, n_clusters=4, seed=13)
    train_loader, val_loader = _make_loaders(vecs, batch_size=32)

    model = RQVAEWithEncoder(
        d_in=4,
        d_latent=2,
        D=2,
        K=4,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
    )
    trainer = RQVAEWithEncoderTrainer(
        model=model,
        cfg=EncoderTrainerConfig(
            epochs=2,
            log_every=100,
            kmeans_init=True,
            early_stopping_patience=1,
        ),
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    trainer.fit(train_loader, val_loader=val_loader)
    step_after_first = trainer.step

    trainer.no_improve_count = trainer.cfg.early_stopping_patience
    trainer.fit(train_loader, val_loader=val_loader)
    assert trainer.step > step_after_first, (
        "second fit() stopped immediately — no_improve_count was not reset"
    )
