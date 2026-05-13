from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.rqvae.joint_model import JointSASRecRQVAE
from src.rqvae.joint_trainer import JointTrainer, JointTrainerConfig
from src.rqvae.model_with_encoder import RQVAEWithEncoder
from src.sasrec.loss import SampledSoftmaxLoss
from src.sasrec.model import SASRec




def _make_sasrec_id(
    n_items: int = 30, max_seq_len: int = 8, d_model: int = 16
) -> SASRec:
    torch.manual_seed(0)
    return SASRec(
        n_items=n_items,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_heads=2,
        n_layers=2,
        dropout=0.0,
        item_source="trainable",
    )


def _make_rqvae(d_in: int = 16, d_latent: int = 16, D: int = 2, K: int = 8) -> RQVAEWithEncoder:
    torch.manual_seed(0)
    return RQVAEWithEncoder(
        d_in=d_in,
        d_latent=d_latent,
        D=D,
        K=K,
        encoder_hidden_dims=[],
        decoder_hidden_dims=[],
        activation="gelu",
        dropout=0.0,
        ema_decay=0.99,
        dead_code_threshold=1.0,
        init_range=0.02,
    )


def _make_batch(
    batch_size: int = 4, n_items: int = 30, max_seq_len: int = 8, d_in: int = 16
) -> dict:
    torch.manual_seed(0)
    lengths = torch.tensor([max_seq_len, max_seq_len - 1, max_seq_len, max_seq_len - 2])
    assert lengths.shape[0] == batch_size
    items = torch.randint(1, n_items, (int(lengths.sum().item()),), dtype=torch.long)
    positives = torch.randint(1, n_items, (int(lengths.sum().item()),), dtype=torch.long)
    z = torch.randn(batch_size, d_in)
    return {"items": items, "positives": positives, "lengths": lengths, "codes": z}




def test_joint_warm_start_equals_sasrec():
    """At init with warm_start=True, fused == h regardless of encoder/codebooks."""
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, warm_start=True).eval()

    batch = _make_batch()
    with torch.no_grad():
        h, mask = sasrec(batch["items"], batch["lengths"])
        fused, mask_j = model(batch["items"], batch["lengths"], batch["codes"])

    assert torch.equal(mask, mask_j)
    assert torch.allclose(fused, h, atol=1e-6)


def test_joint_warm_start_code_proj_is_zero():
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, warm_start=True)
    assert torch.all(model.code_proj.weight == 0.0)
    assert torch.all(model.code_proj.bias == 0.0)


def test_joint_sasrec_frozen_by_default():
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, freeze_sasrec=True)
    for p in model.sasrec.parameters():
        assert not p.requires_grad
    for p in model.rqvae.encoder.parameters():
        assert p.requires_grad
    for p in model.rqvae.decoder.parameters():
        assert p.requires_grad
    for p in model.code_proj.parameters():
        assert p.requires_grad


def test_joint_train_keeps_sasrec_in_eval():
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae)
    model.train()
    assert not model.sasrec.training
    assert model.rqvae.training
    assert model.training


def test_forward_and_forward_train_return_same_fused():
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, warm_start=False).eval()

    batch = _make_batch()
    with torch.no_grad():
        fused_a, mask_a = model(batch["items"], batch["lengths"], batch["codes"])
        out = model.forward_train(batch["items"], batch["lengths"], batch["codes"])

    assert torch.allclose(fused_a, out["fused"], atol=1e-6)
    assert torch.equal(mask_a, out["mask"])




def test_recsys_grad_reaches_encoder_decoder_code_proj():
    """Backward on recsys loss alone must populate gradients on all trainable heads."""
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, warm_start=False)

    popularity = torch.ones(sasrec.item_matrix().shape[0])
    loss_fn = SampledSoftmaxLoss(
        item_encoder=sasrec.item_encoder,
        n_items=popularity.shape[0],
        popularity=popularity,
        n_uniform=32,
        init_temperature=0.05,
    )

    batch = _make_batch()
    out = model.forward_train(batch["items"], batch["lengths"], batch["codes"])
    recsys = loss_fn(out["fused"], out["mask"], batch["positives"])
    recsys.backward()

    assert model.code_proj.weight.grad is not None
    assert model.code_proj.weight.grad.abs().sum().item() > 0.0
    enc_params = list(model.rqvae.encoder.parameters())
    dec_params = list(model.rqvae.decoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in enc_params)
    assert all(p.grad is None or p.grad.abs().sum().item() == 0 for p in dec_params)

    for p in model.sasrec.parameters():
        assert p.grad is None or p.grad.abs().sum().item() == 0.0


def test_codebook_buffers_have_no_grad():
    """Codebooks are buffers — they never enter the autograd graph."""
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, warm_start=False)
    for vq in model.rqvae.rq._vqs():
        assert not vq.codebook.requires_grad
        assert vq.ema_cluster_size is not None
        assert not vq.ema_cluster_size.requires_grad




def _make_trainer(tmp_path: Path, lambda_rec: float = 1.0):
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae(d_in=sasrec.d_model, d_latent=sasrec.d_model)
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, warm_start=True)

    popularity = torch.ones(sasrec.item_matrix().shape[0])
    loss_fn = SampledSoftmaxLoss(
        item_encoder=sasrec.item_encoder,
        n_items=popularity.shape[0],
        popularity=popularity,
        n_uniform=32,
        init_temperature=0.05,
    )

    def _eval_fn(_m):
        return {"ndcg@10": 0.0}

    cfg = JointTrainerConfig(
        epochs=1,
        lr=1e-3,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        log_every=1,
        eval_every=0,
        early_stopping_patience=0,
        commitment_cost=0.25,
        lambda_rec=lambda_rec,
        kmeans_init=False,
        dead_code_reset_every=0,
    )
    trainer = JointTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=_eval_fn,
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    return trainer, model, loss_fn


def test_train_step_keeps_sasrec_weights_unchanged(tmp_path):
    trainer, model, _ = _make_trainer(tmp_path)
    before = {n: p.detach().clone() for n, p in model.sasrec.named_parameters()}
    batch = _make_batch(d_in=model.d_latent)
    with torch.no_grad():
        for vq in model.rqvae.rq._vqs():
            vq._initialized.fill_(True)
    trainer._train_step(batch)
    after = {n: p.detach().clone() for n, p in model.sasrec.named_parameters()}
    for n in before:
        assert torch.equal(before[n], after[n]), f"SASRec param '{n}' changed during joint step"


def test_train_step_moves_code_proj_away_from_zero(tmp_path):
    trainer, model, _ = _make_trainer(tmp_path)
    assert float(model.code_proj.weight.norm().item()) == 0.0

    batch = _make_batch(d_in=model.d_latent)
    with torch.no_grad():
        for vq in model.rqvae.rq._vqs():
            vq._initialized.fill_(True)
    trainer._train_step(batch)

    assert float(model.code_proj.weight.norm().item()) > 0.0


def test_train_step_updates_codebooks_via_ema(tmp_path):
    trainer, model, _ = _make_trainer(tmp_path)
    batch = _make_batch(d_in=model.d_latent)
    with torch.no_grad():
        for vq in model.rqvae.rq._vqs():
            vq._initialized.fill_(True)
    before = [vq.codebook.detach().clone() for vq in model.rqvae.rq._vqs()]
    trainer._train_step(batch)
    after = [vq.codebook.detach().clone() for vq in model.rqvae.rq._vqs()]
    any_changed = any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))
    assert any_changed, "codebooks did not change after EMA update"


def test_train_step_lambda_rec_zero_decoder_gets_recon_grad(tmp_path):
    """With λ_rec=0 the total loss is recon+commit; decoder must still learn."""
    trainer, model, _ = _make_trainer(tmp_path, lambda_rec=0.0)
    batch = _make_batch(d_in=model.d_latent)
    with torch.no_grad():
        for vq in model.rqvae.rq._vqs():
            vq._initialized.fill_(True)
    dec_params = list(model.rqvae.decoder.parameters())
    before = [p.detach().clone() for p in dec_params]
    trainer._train_step(batch)
    after = [p.detach().clone() for p in dec_params]
    any_changed = any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))
    assert any_changed, "decoder did not change even though recon loss is active"




def test_joint_unfrozen_grads_flow_into_sasrec():
    """With freeze_sasrec=False, backward must populate SASRec grads."""
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, freeze_sasrec=False, warm_start=False)

    popularity = torch.ones(sasrec.item_matrix().shape[0])
    loss_fn = SampledSoftmaxLoss(
        item_encoder=sasrec.item_encoder,
        n_items=popularity.shape[0],
        popularity=popularity,
        n_uniform=32,
        init_temperature=0.05,
    )

    batch = _make_batch()
    out = model.forward_train(batch["items"], batch["lengths"], batch["codes"])
    loss_fn(out["fused"], out["mask"], batch["positives"]).backward()

    any_nonzero = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0
        for p in model.sasrec.parameters()
    )
    assert any_nonzero, "no SASRec param received a gradient under freeze=False"


def test_joint_unfrozen_train_keeps_sasrec_in_train():
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae()
    model = JointSASRecRQVAE(sasrec=sasrec, rqvae=rqvae, freeze_sasrec=False).train()
    assert model.sasrec.training
    assert model.rqvae.training


def _make_trainer_unfrozen(tmp_path: Path, lr_backbone: float | None = 1e-4):
    sasrec = _make_sasrec_id()
    rqvae = _make_rqvae(d_in=sasrec.d_model, d_latent=sasrec.d_model)
    model = JointSASRecRQVAE(
        sasrec=sasrec, rqvae=rqvae, warm_start=True, freeze_sasrec=False
    )

    popularity = torch.ones(sasrec.item_matrix().shape[0])
    loss_fn = SampledSoftmaxLoss(
        item_encoder=sasrec.item_encoder,
        n_items=popularity.shape[0],
        popularity=popularity,
        n_uniform=32,
        init_temperature=0.05,
    )

    def _eval_fn(_m):
        return {"ndcg@10": 0.0}

    cfg = JointTrainerConfig(
        epochs=1, lr=1e-3, weight_decay=1e-2,
        lr_backbone=lr_backbone, weight_decay_backbone=1e-4,
        grad_clip_norm=1.0, log_every=1, eval_every=0, early_stopping_patience=0,
        commitment_cost=0.25, lambda_rec=1.0,
        kmeans_init=False, dead_code_reset_every=0,
    )
    trainer = JointTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=_eval_fn,
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
    )
    return trainer, model


def test_joint_unfrozen_optimizer_has_two_param_groups(tmp_path):
    trainer, _ = _make_trainer_unfrozen(tmp_path, lr_backbone=1e-4)
    groups = trainer.optimizer.param_groups
    assert len(groups) == 2
    assert float(groups[0]["lr"]) == 1e-3
    assert float(groups[1]["lr"]) == 1e-4


def test_joint_unfrozen_step_updates_sasrec(tmp_path):
    trainer, model = _make_trainer_unfrozen(tmp_path)
    batch = _make_batch(d_in=model.d_latent)
    with torch.no_grad():
        for vq in model.rqvae.rq._vqs():
            vq._initialized.fill_(True)
    before = {n: p.detach().clone() for n, p in model.sasrec.named_parameters()}
    trainer._train_step(batch)
    after = {n: p.detach().clone() for n, p in model.sasrec.named_parameters()}
    any_changed = any(not torch.equal(before[n], after[n]) for n in before)
    assert any_changed, "SASRec weights did not change during unfrozen joint step"


def test_joint_frozen_default_has_one_param_group(tmp_path):
    """Regression: default (freeze_sasrec=True) still uses a single group."""
    trainer, _, _ = _make_trainer(tmp_path)
    assert len(trainer.optimizer.param_groups) == 1


def test_train_step_lambda_rec_zero_code_proj_unchanged(tmp_path):
    """With λ_rec=0 the recsys path contributes zero — code_proj stays at zero."""
    trainer, model, _ = _make_trainer(tmp_path, lambda_rec=0.0)
    batch = _make_batch(d_in=model.d_latent)
    with torch.no_grad():
        for vq in model.rqvae.rq._vqs():
            vq._initialized.fill_(True)
    before_w = model.code_proj.weight.detach().clone()
    before_b = model.code_proj.bias.detach().clone()
    trainer._train_step(batch)
    assert torch.allclose(model.code_proj.weight, before_w, atol=0.0)
    assert torch.allclose(model.code_proj.bias, before_b, atol=0.0)
