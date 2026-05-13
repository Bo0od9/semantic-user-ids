from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.fusion.code_source import (
    LearnableHierarchicalCodes,
    PrecomputedVectors,
    build_permuted_user_codes,
)
from src.fusion.collate import collate_fusion_eval, collate_fusion_train
from src.fusion.dataset import FusionEvalDataset, FusionTrainDataset
from src.fusion.model import FusionModel
from src.fusion.trainer import FusionTrainer
from src.sasrec.loss import SampledSoftmaxLoss
from src.sasrec.model import SASRec
from src.sasrec.trainer import TrainerConfig


def _make_sasrec_id(n_items: int = 30, max_seq_len: int = 8, d_model: int = 16) -> SASRec:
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




def test_learnable_hierarchical_codes_sum_matches_manual():
    torch.manual_seed(0)
    D, K, d_code = 4, 8, 5
    src = LearnableHierarchicalCodes(D=D, K=K, d_code=d_code)
    codes = torch.tensor([[1, 2, 3, 4], [0, 5, 6, 7]], dtype=torch.long)
    out = src(codes)
    assert out.shape == (2, d_code)
    expected_0 = (
        src.tables[0].weight[1]
        + src.tables[1].weight[2]
        + src.tables[2].weight[3]
        + src.tables[3].weight[4]
    )
    expected_1 = (
        src.tables[0].weight[0]
        + src.tables[1].weight[5]
        + src.tables[2].weight[6]
        + src.tables[3].weight[7]
    )
    assert torch.allclose(out[0], expected_0, atol=1e-6)
    assert torch.allclose(out[1], expected_1, atol=1e-6)


def test_learnable_hierarchical_codes_level_mask_zeroes_levels():
    torch.manual_seed(0)
    D, K, d_code = 4, 8, 5
    src = LearnableHierarchicalCodes(D=D, K=K, d_code=d_code)
    codes = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    level_mask = torch.tensor([True, False, False, False])
    masked = src(codes, level_mask=level_mask)
    expected = src.tables[0].weight[1].unsqueeze(0)
    assert torch.allclose(masked, expected, atol=1e-6)

    full = src(codes)
    assert not torch.allclose(full, masked, atol=1e-3)


def test_learnable_hierarchical_codes_all_levels_masked_is_zero():
    torch.manual_seed(0)
    D, K, d_code = 4, 8, 5
    src = LearnableHierarchicalCodes(D=D, K=K, d_code=d_code)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)
    level_mask = torch.zeros(D, dtype=torch.bool)
    out = src(codes, level_mask=level_mask)
    assert out.shape == (2, d_code)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-7)


def test_learnable_hierarchical_codes_rejects_wrong_D():
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    codes = torch.tensor([[1, 2, 3]], dtype=torch.long)
    with pytest.raises(AssertionError):
        src(codes)




def test_precomputed_vectors_identity_lookup():
    table = torch.randn(5, 8)
    src = PrecomputedVectors(vectors=table.clone())
    assert not any(p.requires_grad for p in src.parameters())
    out = src(torch.tensor([2, 0, 4]))
    assert out.shape == (3, 8)
    assert torch.allclose(out, table[[2, 0, 4]], atol=1e-7)


def test_precomputed_vectors_no_learnable_parameters():
    """PrecomputedVectors holds its table as a buffer, not a Parameter. The"""
    table = torch.randn(3, 4)
    src = PrecomputedVectors(vectors=table.clone())
    out = src(torch.tensor([0, 1, 2]))
    assert not out.requires_grad
    assert list(src.parameters()) == []


def test_precomputed_vectors_d_code_property():
    table = torch.randn(10, 12)
    src = PrecomputedVectors(vectors=table)
    assert src.d_code == 12




def test_fusion_model_forward_shape():
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 5
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(sasrec=sasrec, code_source=src)

    items = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    lengths = torch.tensor([3, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    h, mask = model(items, lengths, codes)
    assert h.shape == (2, 3, 16)
    assert mask.shape == (2, 3)
    assert mask.sum().item() == 5


def test_fusion_item_matrix_is_sasrec_item_matrix():
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=20, max_seq_len=6, d_model=8)
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src)
    assert torch.equal(model.item_matrix(), sasrec.item_matrix())


def test_fusion_freezes_sasrec_requires_grad():
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src)
    for name, p in model.sasrec.named_parameters():
        assert not p.requires_grad, f"SASRec param {name} should be frozen"


def test_fusion_keeps_sasrec_in_eval_mode():
    """Even when FusionModel.train() is called, the SASRec backbone must"""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src)

    model.train()
    assert model.training
    assert not model.sasrec.training
    assert model.code_source.training
    assert model.code_proj.training

    model.eval()
    assert not model.training
    assert not model.sasrec.training


def test_fusion_sasrec_params_unchanged_after_optim_step():
    torch.manual_seed(0)
    sasrec = _make_sasrec_id()
    d_code = 5
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(sasrec=sasrec, code_source=src)

    sasrec_snap = {n: p.detach().clone() for n, p in model.sasrec.named_parameters()}

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0
    opt = torch.optim.Adam(trainable, lr=1e-1)

    items = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    lengths = torch.tensor([3, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    for _ in range(3):
        h, _ = model(items, lengths, codes)
        loss = h.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    for n, p in model.sasrec.named_parameters():
        assert torch.equal(p, sasrec_snap[n]), f"SASRec param {n} was modified"


def test_fusion_learnable_tables_and_code_proj_update():
    """Both ``LearnableHierarchicalCodes`` tables and ``code_proj`` weights"""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id()
    d_code = 5
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(sasrec=sasrec, code_source=src, warm_start=False)

    src_snap = {n: p.detach().clone() for n, p in model.code_source.named_parameters()}
    proj_snap = {n: p.detach().clone() for n, p in model.code_proj.named_parameters()}

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=1e-1)

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    for _ in range(3):
        h, _ = model(items, lengths, codes)
        loss = h.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert any(
        not torch.equal(p, src_snap[n])
        for n, p in model.code_source.named_parameters()
    ), "learnable code tables did not update"
    assert any(
        not torch.equal(p, proj_snap[n])
        for n, p in model.code_proj.named_parameters()
    ), "code_proj did not update"


def test_fusion_warm_start_equals_sasrec_at_init():
    """With ``warm_start=True`` (default) the residual ``code_proj`` is"""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 7
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(sasrec=sasrec, code_source=src, warm_start=True)
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        fused, _ = model(items, lengths, codes)
        h_raw, _ = model.sasrec(items, lengths)
    assert torch.allclose(fused, h_raw, atol=1e-6)


def test_fusion_no_warm_start_differs_from_sasrec():
    """With ``warm_start=False`` ``code_proj`` is Xavier-initialised so its"""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 5
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(sasrec=sasrec, code_source=src, warm_start=False)
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        fused, _ = model(items, lengths, codes)
        h_raw, _ = model.sasrec(items, lengths)
    assert not torch.allclose(fused, h_raw, atol=1e-2)


def test_fusion_residual_add_layout_matches_manual():
    """FusionModel assembles output as ``h + code_proj(code_vec)``, with the"""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 7
    table = torch.randn(5, d_code)
    src = PrecomputedVectors(vectors=table.clone())
    model = FusionModel(sasrec=sasrec, code_source=src, warm_start=False)
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    user_idx = torch.tensor([0, 3], dtype=torch.long)

    with torch.no_grad():
        h_fused, _ = model(items, lengths, user_idx)

        h_raw, _ = model.sasrec(items, lengths)
        code_vec = model.code_source(user_idx)
        contrib = model.code_proj(code_vec).unsqueeze(1)
        expected = h_raw + contrib

    assert torch.allclose(h_fused, expected, atol=1e-6)


def test_fusion_level_mask_propagates_through_model():
    """``level_mask`` forwarded to ``LearnableHierarchicalCodes``: zeroing all"""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    D, d_code = 4, 5
    src = LearnableHierarchicalCodes(D=D, K=8, d_code=d_code)
    model = FusionModel(sasrec=sasrec, code_source=src, warm_start=False)
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        full, _ = model(items, lengths, codes)
        level_mask = torch.zeros(D, dtype=torch.bool)
        masked, _ = model(items, lengths, codes, level_mask=level_mask)

        h_raw, _ = model.sasrec(items, lengths)
        zero_vec = torch.zeros(h_raw.shape[0], d_code)
        expected_contrib = model.code_proj(zero_vec).unsqueeze(1)
        expected_masked = h_raw + expected_contrib

    assert torch.allclose(masked, expected_masked, atol=1e-6)
    assert not torch.allclose(full, masked, atol=1e-3)


def test_fusion_gradients_only_on_trainable_heads():
    """Sampled-softmax loss on fused output yields gradients on code_source"""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 5
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(sasrec=sasrec, code_source=src, warm_start=False)

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )

    items = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    positives = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long)
    lengths = torch.tensor([3, 3], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    model.train()
    h, mask = model(items, lengths, codes)
    loss = loss_fn(h, mask, positives)
    assert torch.isfinite(loss)
    loss.backward()

    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.code_source.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.code_proj.parameters()
    )
    for p in model.sasrec.parameters():
        assert p.grad is None




def test_fusion_rejects_unknown_mode():
    """An invalid ``fusion_mode`` is caught in ``__init__`` before any parameters are built."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    with pytest.raises(ValueError, match="fusion_mode"):
        FusionModel(sasrec=sasrec, code_source=src, fusion_mode="concat-linear")  # type: ignore[arg-type]


@pytest.mark.parametrize("fusion_mode", ["residual_add", "film", "gated"])
def test_fusion_model_forward_shape_all_modes(fusion_mode):
    """Forward-shape invariant ``(fused, mask)`` holds in all three modes."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode=fusion_mode)

    items = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    lengths = torch.tensor([3, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    h, mask = model(items, lengths, codes)
    assert h.shape == (2, 3, 16)
    assert mask.shape == (2, 3)
    assert mask.sum().item() == 5


@pytest.mark.parametrize("fusion_mode", ["residual_add", "film", "gated"])
def test_fusion_warm_start_equals_sasrec_all_modes(fusion_mode):
    """Warm-start invariance: code contribution is zero at initialisation in every mode."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 7
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=True, fusion_mode=fusion_mode
    )
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        fused, _ = model(items, lengths, codes)
        h_raw, _ = model.sasrec(items, lengths)
    assert torch.allclose(fused, h_raw, atol=1e-6), (
        f"fusion_mode={fusion_mode} warm-start invariance broken"
    )


def test_fusion_film_no_warm_start_differs_from_sasrec():
    """With ``warm_start=False`` ``film_scale`` / ``film_shift`` get Xavier init -> contribution differs from SASRec."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=False, fusion_mode="film"
    )
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        fused, _ = model(items, lengths, codes)
        h_raw, _ = model.sasrec(items, lengths)
    assert not torch.allclose(fused, h_raw, atol=1e-2)


def test_fusion_gated_no_warm_start_differs_from_sasrec():
    """With ``warm_start=False`` ``code_proj`` has Xavier init -> contribution differs from SASRec."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=False, fusion_mode="gated"
    )
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        fused, _ = model(items, lengths, codes)
        h_raw, _ = model.sasrec(items, lengths)
    assert not torch.allclose(fused, h_raw, atol=1e-2)


def test_fusion_film_layout_matches_manual():
    """FiLM formula: ``fused = h * (1 + film_scale(code_vec)) + film_shift(code_vec)``."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 5
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=False, fusion_mode="film"
    )
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        fused, _ = model(items, lengths, codes)

        h_raw, _ = model.sasrec(items, lengths)
        code_vec = model.code_source(codes)
        scale = model.film_scale(code_vec).unsqueeze(1)
        shift = model.film_shift(code_vec).unsqueeze(1)
        expected = h_raw * (1.0 + scale) + shift

    assert torch.allclose(fused, expected, atol=1e-6)


def test_fusion_gated_layout_matches_manual():
    """Gated formula: ``fused = h + sigmoid(gate_proj([h, code_broadcast])) * code``."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 5
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=False, fusion_mode="gated"
    )
    model.eval()

    items = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        fused, _ = model(items, lengths, codes)

        h_raw, _ = model.sasrec(items, lengths)
        code_vec = model.code_source(codes)
        code_broadcast = code_vec.unsqueeze(1).expand(h_raw.shape[0], h_raw.shape[1], -1)
        gate = torch.sigmoid(
            model.gate_proj(torch.cat([h_raw, code_broadcast], dim=-1))
        )
        contrib = model.code_proj(code_vec).unsqueeze(1)
        expected = h_raw + gate * contrib

    assert torch.allclose(fused, expected, atol=1e-6)


def test_fusion_film_creates_scale_and_shift_modules():
    """In film mode ``film_scale`` and ``film_shift`` must appear; ``gate_proj`` must not."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="film")
    assert hasattr(model, "film_scale") and isinstance(model.film_scale, torch.nn.Linear)
    assert hasattr(model, "film_shift") and isinstance(model.film_shift, torch.nn.Linear)
    assert not hasattr(model, "gate_proj")


def test_fusion_gated_creates_gate_proj_module():
    """In gated mode ``gate_proj`` must appear; ``film_scale`` and ``film_shift`` must not."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="gated")
    assert hasattr(model, "gate_proj") and isinstance(model.gate_proj, torch.nn.Linear)
    assert model.gate_proj.in_features == model.d_model + model.d_code
    assert model.gate_proj.out_features == model.d_model
    assert not hasattr(model, "film_scale")
    assert not hasattr(model, "film_shift")


def test_fusion_residual_add_has_no_extra_modules():
    """The default ``residual_add`` mode does not create ``film_*`` or ``gate_proj``."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src)
    assert not hasattr(model, "film_scale")
    assert not hasattr(model, "film_shift")
    assert not hasattr(model, "gate_proj")


def test_fusion_code_head_parameters_residual_add():
    """``code_head_parameters`` in ``residual_add`` returns exactly the code projection."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="residual_add")
    head_ids = {id(p) for p in model.code_head_parameters()}
    expected = {id(p) for p in model.code_proj.parameters()}
    assert head_ids == expected


def test_fusion_code_head_parameters_film_includes_scale_shift():
    """``code_head_parameters`` in film mode covers ``code_proj`` plus ``film_scale`` and ``film_shift``."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="film")
    head_ids = {id(p) for p in model.code_head_parameters()}
    expected = (
        {id(p) for p in model.code_proj.parameters()}
        | {id(p) for p in model.film_scale.parameters()}
        | {id(p) for p in model.film_shift.parameters()}
    )
    assert head_ids == expected


def test_fusion_code_head_parameters_gated_includes_gate_proj():
    """``code_head_parameters`` in gated mode covers ``code_proj`` plus ``gate_proj``."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="gated")
    head_ids = {id(p) for p in model.code_head_parameters()}
    expected = (
        {id(p) for p in model.code_proj.parameters()}
        | {id(p) for p in model.gate_proj.parameters()}
    )
    assert head_ids == expected


def test_fusion_film_optimizer_code_group_covers_scale_shift(tmp_path):
    """Trainer-level: the Adam code group for film must include ``film_scale`` and ``film_shift``."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="film")

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-3,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )
    code_group_ids = {id(p) for p in trainer.optimizer.param_groups[0]["params"]}
    expected_code = (
        {id(p) for p in model.film_scale.parameters()}
        | {id(p) for p in model.film_shift.parameters()}
        | {id(p) for p in model.code_source.parameters()}
    )
    assert code_group_ids == expected_code
    code_proj_ids = {id(p) for p in model.code_proj.parameters()}
    assert code_group_ids.isdisjoint(code_proj_ids)


def test_fusion_gated_optimizer_code_group_covers_gate_proj(tmp_path):
    """Trainer-level: in ``fusion_mode=gated`` the Adam code group includes ``gate_proj``."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="gated")

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-3,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )
    code_group_ids = {id(p) for p in trainer.optimizer.param_groups[0]["params"]}
    expected_code = (
        {id(p) for p in model.code_proj.parameters()}
        | {id(p) for p in model.gate_proj.parameters()}
        | {id(p) for p in model.code_source.parameters()}
    )
    assert code_group_ids == expected_code


def test_fusion_film_backward_updates_scale_shift(tmp_path):
    """After a few steps with ``warm_start=False`` ``film_scale`` / ``film_shift`` / ``code_source`` are updated."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=False, fusion_mode="film"
    )

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-2,
        weight_decay=0.0,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )

    scale_snap = {n: p.detach().clone() for n, p in model.film_scale.named_parameters()}
    shift_snap = {n: p.detach().clone() for n, p in model.film_shift.named_parameters()}

    batch = {
        "items": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long),
        "positives": torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),
        "lengths": torch.tensor([3, 3], dtype=torch.long),
        "codes": torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long),
    }
    for _ in range(5):
        trainer._train_step(batch)

    assert any(
        not torch.equal(p, scale_snap[n])
        for n, p in model.film_scale.named_parameters()
    ), "film_scale didn't update — параметр выпал из оптимизатора"
    assert any(
        not torch.equal(p, shift_snap[n])
        for n, p in model.film_shift.named_parameters()
    ), "film_shift didn't update — параметр выпал из оптимизатора"


def test_fusion_gated_backward_updates_gate_proj(tmp_path):
    """After a few steps with ``warm_start=False`` ``gate_proj`` receives gradients."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=False, fusion_mode="gated"
    )

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-2,
        weight_decay=0.0,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )

    gate_snap = {n: p.detach().clone() for n, p in model.gate_proj.named_parameters()}
    batch = {
        "items": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long),
        "positives": torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),
        "lengths": torch.tensor([3, 3], dtype=torch.long),
        "codes": torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long),
    }
    for _ in range(5):
        trainer._train_step(batch)

    assert any(
        not torch.equal(p, gate_snap[n])
        for n, p in model.gate_proj.named_parameters()
    ), "gate_proj didn't update — параметр выпал из оптимизатора"




def test_fusion_film_code_proj_frozen_after_init():
    """In film mode ``code_proj`` is frozen immediately (``requires_grad=False``)."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="film")
    assert not model.code_proj.weight.requires_grad
    assert not model.code_proj.bias.requires_grad


def test_fusion_film_code_proj_active_in_residual_and_gated():
    """Sanity: in ``residual_add`` and gated ``code_proj`` remains trainable."""
    sasrec = _make_sasrec_id()
    src = LearnableHierarchicalCodes(D=2, K=4, d_code=3)
    for mode in ("residual_add", "gated"):
        model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode=mode)
        assert model.code_proj.weight.requires_grad, (
            f"code_proj.weight must remain trainable in fusion_mode={mode}"
        )
        assert model.code_proj.bias.requires_grad


def test_fusion_film_code_proj_stays_zero_after_training(tmp_path):
    """After a few Adam steps with ``warm_start=True`` ``code_proj`` in film stays at zero."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=True, fusion_mode="film"
    )

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-2,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=1e-2,
    )

    batch = {
        "items": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long),
        "positives": torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),
        "lengths": torch.tensor([3, 3], dtype=torch.long),
        "codes": torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long),
    }
    for _ in range(10):
        trainer._train_step(batch)

    assert model.code_proj.weight.norm().item() == 0.0
    assert model.code_proj.bias.norm().item() == 0.0




def _build_trainer_for_checkpoint(tmp_path, fusion_mode: str):
    """Minimal ``FusionTrainer`` for checkpoint round-trip checks."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=False, fusion_mode=fusion_mode
    )

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-2,
        weight_decay=0.0,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )
    return trainer


@pytest.mark.parametrize("fusion_mode", ["residual_add", "film", "gated"])
def test_fusion_checkpoint_roundtrip_restores_head(tmp_path, fusion_mode):
    """Checkpoint round-trip: ``_checkpoint`` saves all head parameters including mode-specific ones."""
    trainer = _build_trainer_for_checkpoint(tmp_path, fusion_mode)
    model = trainer.model

    head_snap = {n: t.detach().clone() for n, t in trainer._head_state_dict().items()}
    assert head_snap, "head_state_dict пустой — это не должно происходить ни в одном режиме"

    trainer._checkpoint("model_best.pth")

    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.5)

    head_after_mutation = trainer._head_state_dict()
    assert any(
        not torch.equal(head_after_mutation[n], head_snap[n])
        for n in head_snap
        if head_snap[n].requires_grad or head_snap[n].dtype.is_floating_point
    ), "мутация не изменила head — тест становится тавтологичным"

    trainer._load_checkpoint("model_best.pth")

    head_restored = trainer._head_state_dict()
    assert set(head_restored.keys()) == set(head_snap.keys()), (
        f"набор ключей head поменялся: "
        f"+{set(head_restored) - set(head_snap)} -{set(head_snap) - set(head_restored)}"
    )
    for n, expected in head_snap.items():
        got = head_restored[n]
        assert torch.equal(got, expected), (
            f"head ключ {n} не восстановился после _load_checkpoint в режиме "
            f"{fusion_mode}: max|Δ|={(got - expected).abs().max().item():.3e}"
        )


@pytest.mark.parametrize("fusion_mode", ["film", "gated"])
def test_fusion_checkpoint_contains_mode_specific_keys(tmp_path, fusion_mode):
    """Checkpoint under film/gated contains the mode-specific keys."""
    trainer = _build_trainer_for_checkpoint(tmp_path, fusion_mode)
    trainer._checkpoint("model_best.pth")
    state = torch.load(
        tmp_path / "model_best.pth", map_location="cpu", weights_only=True
    )
    keys = set(state["head_state_dict"].keys())
    if fusion_mode == "film":
        assert any(k.startswith("film_scale.") for k in keys), keys
        assert any(k.startswith("film_shift.") for k in keys), keys
    else:
        assert any(k.startswith("gate_proj.") for k in keys), keys
    assert not any(k.startswith("sasrec.") for k in keys), (
        "sasrec.* ключи попали в head_state_dict — нарушение принципа frozen backbone"
    )


def test_fusion_checkpoint_format_residual_add_minimal(tmp_path):
    """Sanity: in ``residual_add`` the checkpoint contains exactly head plus code_source."""
    trainer = _build_trainer_for_checkpoint(tmp_path, "residual_add")
    trainer._checkpoint("model_best.pth")
    state = torch.load(
        tmp_path / "model_best.pth", map_location="cpu", weights_only=True
    )
    keys = set(state["head_state_dict"].keys())
    assert not any(k.startswith("film_") for k in keys)
    assert not any(k.startswith("gate_proj.") for k in keys)
    assert any(k.startswith("code_proj.") for k in keys)
    assert any(k.startswith("code_source.") for k in keys)




def test_build_permuted_user_codes_preserves_marginal_per_level():
    """Row-level shuffle preserves the multiset of full codes (and hence"""
    n_users, D, K = 100, 4, 16
    rng = np.random.default_rng(0)
    codes = rng.integers(0, K, size=(n_users, D), dtype=np.int64)

    permuted = build_permuted_user_codes(codes, seed=42)
    assert permuted.shape == codes.shape

    for d in range(D):
        hist_orig = np.bincount(codes[:, d], minlength=K)
        hist_perm = np.bincount(permuted[:, d], minlength=K)
        assert np.array_equal(hist_orig, hist_perm), f"level {d} marginal differs"

    orig_sorted = codes[np.lexsort(codes.T[::-1])]
    perm_sorted = permuted[np.lexsort(permuted.T[::-1])]
    assert np.array_equal(orig_sorted, perm_sorted)


def test_build_permuted_user_codes_actually_shuffles():
    n_users, D, K = 100, 4, 16
    rng = np.random.default_rng(0)
    codes = rng.integers(0, K, size=(n_users, D), dtype=np.int64)
    permuted = build_permuted_user_codes(codes, seed=42)
    assert not np.array_equal(codes, permuted)


def test_build_permuted_user_codes_deterministic_per_seed():
    n_users, D, K = 50, 4, 8
    rng = np.random.default_rng(1)
    codes = rng.integers(0, K, size=(n_users, D), dtype=np.int64)

    p1 = build_permuted_user_codes(codes, seed=7)
    p2 = build_permuted_user_codes(codes, seed=7)
    assert np.array_equal(p1, p2)
    p3 = build_permuted_user_codes(codes, seed=8)
    assert not np.array_equal(p1, p3)




def test_fusion_train_dataset_wires_codes_to_users():
    sequences = {
        10: np.array([3, 4, 5, 6], dtype=np.int64),
        11: np.array([1, 2], dtype=np.int64),
    }
    user_codes = {
        10: np.array([1, 2, 3, 4], dtype=np.int64),
        11: np.array([5, 6, 7, 0], dtype=np.int64),
    }
    ds = FusionTrainDataset(
        sequences=sequences, user_codes=user_codes, max_seq_len=8, min_len=2
    )
    assert len(ds) == 2
    by_uid = {s["uid"]: s for s in ds}
    assert np.array_equal(by_uid[10]["codes"], user_codes[10])
    assert np.array_equal(by_uid[11]["codes"], user_codes[11])
    assert np.array_equal(by_uid[10]["items"], np.array([3, 4, 5]))
    assert np.array_equal(by_uid[10]["positives"], np.array([4, 5, 6]))


def test_fusion_train_dataset_drops_users_without_codes():
    """A user whose code was not built (missing from ``user_codes``) must"""
    sequences = {
        10: np.array([1, 2, 3], dtype=np.int64),
        11: np.array([4, 5], dtype=np.int64),
        12: np.array([6, 7, 8], dtype=np.int64),
    }
    user_codes = {
        10: np.array([0, 1, 2, 3], dtype=np.int64),
        12: np.array([4, 5, 6, 7], dtype=np.int64),
    }
    ds = FusionTrainDataset(
        sequences=sequences, user_codes=user_codes, max_seq_len=8, min_len=2
    )
    assert len(ds) == 2
    assert set(s["uid"] for s in ds) == {10, 12}


def test_collate_fusion_train_stacks_codes():
    batch = [
        {
            "uid": 10,
            "items": np.array([3, 4, 5], dtype=np.int64),
            "positives": np.array([4, 5, 6], dtype=np.int64),
            "codes": np.array([1, 2, 3, 4], dtype=np.int64),
        },
        {
            "uid": 11,
            "items": np.array([1], dtype=np.int64),
            "positives": np.array([2], dtype=np.int64),
            "codes": np.array([5, 6, 7, 0], dtype=np.int64),
        },
    ]
    out = collate_fusion_train(batch)
    assert out["items"].tolist() == [3, 4, 5, 1]
    assert out["positives"].tolist() == [4, 5, 6, 2]
    assert out["lengths"].tolist() == [3, 1]
    assert out["uids"].tolist() == [10, 11]
    assert out["codes"].tolist() == [[1, 2, 3, 4], [5, 6, 7, 0]]


def test_collate_fusion_eval_stacks_codes():
    batch = [
        {
            "uid": 10,
            "items": np.array([3, 4, 5], dtype=np.int64),
            "codes": np.array([1, 2, 3, 4], dtype=np.int64),
        },
        {
            "uid": 11,
            "items": np.array([1], dtype=np.int64),
            "codes": np.array([5, 6, 7, 0], dtype=np.int64),
        },
    ]
    out = collate_fusion_eval(batch)
    assert out["items"].tolist() == [3, 4, 5, 1]
    assert out["lengths"].tolist() == [3, 1]
    assert out["uids"].tolist() == [10, 11]
    assert out["codes"].tolist() == [[1, 2, 3, 4], [5, 6, 7, 0]]


def test_fusion_train_dataset_accepts_continuous_codes():
    """PrecomputedVectors case: per-user entry is a float vector (e.g. z_pca"""
    sequences = {10: np.array([1, 2, 3], dtype=np.int64)}
    user_codes = {10: np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)}
    ds = FusionTrainDataset(
        sequences=sequences, user_codes=user_codes, max_seq_len=8, min_len=2
    )
    sample = ds[0]
    assert sample["codes"].dtype == np.float32
    assert sample["codes"].shape == (5,)


def test_collate_fusion_train_float_codes():
    batch = [
        {
            "uid": 10,
            "items": np.array([3, 4], dtype=np.int64),
            "positives": np.array([4, 5], dtype=np.int64),
            "codes": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        },
        {
            "uid": 11,
            "items": np.array([1], dtype=np.int64),
            "positives": np.array([2], dtype=np.int64),
            "codes": np.array([0.4, 0.5, 0.6], dtype=np.float32),
        },
    ]
    out = collate_fusion_train(batch)
    assert out["codes"].dtype == torch.float32
    assert out["codes"].shape == (2, 3)




def test_fusion_eval_dataset_filters_users_without_codes():
    prefixes = {
        10: np.array([1, 2, 3], dtype=np.int64),
        11: np.array([4, 5], dtype=np.int64),
    }
    user_codes = {10: np.array([1, 2, 3, 4], dtype=np.int64)}
    ds = FusionEvalDataset(
        prefix_sequences=prefixes,
        user_codes=user_codes,
        max_seq_len=8,
        user_ids_filter={10, 11},
    )
    assert [s["uid"] for s in ds] == [10]


def test_fusion_eval_dataset_sorts_user_ids_ascending():
    prefixes = {
        30: np.array([1, 2], dtype=np.int64),
        10: np.array([3, 4], dtype=np.int64),
        20: np.array([5, 6], dtype=np.int64),
    }
    user_codes = {10: np.zeros(4, dtype=np.int64), 20: np.zeros(4, dtype=np.int64), 30: np.zeros(4, dtype=np.int64)}
    ds = FusionEvalDataset(
        prefix_sequences=prefixes, user_codes=user_codes, max_seq_len=8
    )
    assert [s["uid"] for s in ds] == [10, 20, 30]




def _make_fusion_trainer(tmp_path, *, warm_start: bool, fusion_mode: str = "residual_add"):
    """Build a FusionTrainer + a synthetic batch for stage-1 diagnostic tests."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 5
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=d_code)
    model = FusionModel(
        sasrec=sasrec, code_source=src, warm_start=warm_start, fusion_mode=fusion_mode  # type: ignore[arg-type]
    )

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )

    cfg = TrainerConfig(
        epochs=1,
        lr=1e-3,
        weight_decay=0.0,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
    )
    batch = {
        "items": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long),
        "positives": torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),
        "lengths": torch.tensor([3, 3], dtype=torch.long),
        "codes": torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long),
    }
    return trainer, batch


def test_fusion_train_step_returns_diagnostics_dict(tmp_path):
    """``_train_step`` now returns a dict with per-head grad norms in addition"""
    trainer, batch = _make_fusion_trainer(tmp_path, warm_start=False)
    expected_keys = {"loss", "grad_norm", "code_proj_grad_norm", "code_source_grad_norm"}
    for _ in range(3):
        out = trainer._train_step(batch)
        assert isinstance(out, dict)
        assert set(out.keys()) == expected_keys
        for key, value in out.items():
            assert math.isfinite(value), f"{key} not finite: {value}"
            assert value >= 0.0, f"{key} negative: {value}"
    assert out["code_proj_grad_norm"] > 0.0
    assert out["code_source_grad_norm"] > 0.0


def test_fusion_train_step_code_source_grad_zero_on_warm_start_step0(tmp_path):
    """At step 0 with the default ``warm_start=True``, ``code_proj.weight = 0``"""
    trainer, batch = _make_fusion_trainer(tmp_path, warm_start=True)
    out = trainer._train_step(batch)
    assert math.isfinite(out["code_source_grad_norm"])
    assert out["code_source_grad_norm"] == 0.0
    assert math.isfinite(out["code_proj_grad_norm"])
    assert out["code_proj_grad_norm"] >= 0.0


_BASE_DIAGNOSTIC_KEYS = {
    "code_proj_w_norm",
    "code_proj_b_norm",
    "contrib_norm_mean",
    "contrib_norm_max",
}
_MODE_SPECIFIC_KEYS = {
    "residual_add": set(),
    "film": {
        "film_scale_w_norm",
        "film_scale_b_norm",
        "film_shift_w_norm",
        "film_shift_b_norm",
    },
    "gated": {
        "gate_proj_w_norm",
        "gate_proj_b_norm",
        "gate_activation_mean",
        "gate_activation_max",
    },
}


@pytest.mark.parametrize("fusion_mode", ["residual_add", "film", "gated"])
def test_fusion_diagnostics_finite_nonnegative(tmp_path, fusion_mode):
    """``_fusion_diagnostics`` returns the four base scalars plus mode-specific ones, all finite and non-negative."""
    trainer, batch = _make_fusion_trainer(
        tmp_path, warm_start=False, fusion_mode=fusion_mode
    )
    expected_keys = _BASE_DIAGNOSTIC_KEYS | _MODE_SPECIFIC_KEYS[fusion_mode]
    for _ in range(3):
        trainer._train_step(batch)
    diagnostics = trainer._fusion_diagnostics(batch)
    assert isinstance(diagnostics, dict)
    assert set(diagnostics.keys()) == expected_keys, (
        f"mode={fusion_mode}: got {set(diagnostics.keys())}, expected {expected_keys}"
    )
    for key, value in diagnostics.items():
        assert math.isfinite(value), f"{key} not finite: {value}"
        assert value >= 0.0, f"{key} negative: {value}"
    assert diagnostics["contrib_norm_max"] >= diagnostics["contrib_norm_mean"]
    if fusion_mode == "residual_add":
        assert diagnostics["contrib_norm_mean"] > 0.0
    elif fusion_mode == "film":
        assert diagnostics["film_scale_w_norm"] > 0.0
        assert diagnostics["film_shift_w_norm"] > 0.0
    else:
        assert diagnostics["contrib_norm_mean"] > 0.0
        assert 0.0 <= diagnostics["gate_activation_mean"] <= 1.0
        assert 0.0 <= diagnostics["gate_activation_max"] <= 1.0


@pytest.mark.parametrize("fusion_mode", ["residual_add", "film", "gated"])
def test_fusion_diagnostics_zero_on_warm_start_init(tmp_path, fusion_mode):
    """Before the first backward pass with ``warm_start=True`` all three modes report zero contribution."""
    trainer, batch = _make_fusion_trainer(
        tmp_path, warm_start=True, fusion_mode=fusion_mode
    )
    diagnostics = trainer._fusion_diagnostics(batch)
    assert diagnostics["code_proj_w_norm"] == 0.0
    assert diagnostics["code_proj_b_norm"] == 0.0
    assert diagnostics["contrib_norm_mean"] == 0.0
    assert diagnostics["contrib_norm_max"] == 0.0
    if fusion_mode == "film":
        assert diagnostics["film_scale_w_norm"] == 0.0
        assert diagnostics["film_scale_b_norm"] == 0.0
        assert diagnostics["film_shift_w_norm"] == 0.0
        assert diagnostics["film_shift_b_norm"] == 0.0
    elif fusion_mode == "gated":
        assert diagnostics["gate_proj_w_norm"] > 0.0
        assert 0.0 < diagnostics["gate_activation_mean"] < 1.0
        assert 0.0 < diagnostics["gate_activation_max"] <= 1.0


def test_fusion_diagnostics_preserves_model_training_mode(tmp_path):
    """The diagnostic helper temporarily flips the model to eval mode but"""
    trainer, batch = _make_fusion_trainer(tmp_path, warm_start=False)
    trainer.model.train()
    assert trainer.model.training
    trainer._fusion_diagnostics(batch)
    assert trainer.model.training
    assert not trainer.model.sasrec.training

    trainer.model.eval()
    assert not trainer.model.training
    trainer._fusion_diagnostics(batch)
    assert not trainer.model.training




def _build_trainer_for_optim(
    tmp_path,
    *,
    cfg_weight_decay: float = 1e-2,
    code_weight_decay: float | None = None,
) -> FusionTrainer:
    """Minimal FusionTrainer for asserting optimizer structure only."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(sasrec=sasrec, code_source=src)

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-3,
        weight_decay=cfg_weight_decay,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    return FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=code_weight_decay,
    )


def test_fusion_optimizer_has_two_param_groups(tmp_path):
    """Stage-2: the optimizer always exposes exactly two param-groups —"""
    trainer = _build_trainer_for_optim(tmp_path)
    assert len(trainer.optimizer.param_groups) == 2


def test_fusion_optimizer_code_wd_zero_when_kwarg_zero(tmp_path):
    """When ``code_weight_decay=0.0`` the code-group's weight_decay must be"""
    trainer = _build_trainer_for_optim(
        tmp_path, cfg_weight_decay=1e-2, code_weight_decay=0.0
    )
    groups = trainer.optimizer.param_groups
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.0
    assert groups[1]["weight_decay"] == 0.0
    assert trainer.code_weight_decay == 0.0


def test_fusion_optimizer_code_wd_fallback_to_cfg_weight_decay(tmp_path):
    """When ``code_weight_decay=None`` (default) the code-group inherits"""
    trainer = _build_trainer_for_optim(
        tmp_path, cfg_weight_decay=5e-3, code_weight_decay=None
    )
    groups = trainer.optimizer.param_groups
    assert groups[0]["weight_decay"] == 5e-3
    assert groups[1]["weight_decay"] == 0.0
    assert trainer.code_weight_decay == 5e-3


def test_fusion_optimizer_code_wd_explicit_overrides_cfg(tmp_path):
    """An explicit ``code_weight_decay`` overrides ``cfg.weight_decay`` for"""
    trainer = _build_trainer_for_optim(
        tmp_path, cfg_weight_decay=1e-2, code_weight_decay=3e-4
    )
    groups = trainer.optimizer.param_groups
    assert groups[0]["weight_decay"] == 3e-4
    assert groups[1]["weight_decay"] == 0.0
    assert trainer.code_weight_decay == 3e-4


def test_fusion_optimizer_code_group_contains_only_code_params(tmp_path):
    """Sanity: code-group params come from ``code_proj`` and ``code_source``;"""
    trainer = _build_trainer_for_optim(tmp_path)
    code_params = {id(p) for p in trainer.optimizer.param_groups[0]["params"]}
    other_params = {id(p) for p in trainer.optimizer.param_groups[1]["params"]}

    expected_code = {id(p) for p in trainer.model.code_proj.parameters()} | {
        id(p) for p in trainer.model.code_source.parameters()
    }
    expected_other = {id(p) for p in trainer.loss_fn.parameters() if p.requires_grad}

    assert code_params == expected_code
    assert other_params == expected_other
    sasrec_ids = {id(p) for p in trainer.model.sasrec.parameters()}
    assert sasrec_ids.isdisjoint(code_params)
    assert sasrec_ids.isdisjoint(other_params)


def test_fusion_optimizer_with_precomputed_vectors(tmp_path):
    """§3.2 path: ``PrecomputedVectors`` carries the per-user table as a"""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    d_code = 7
    src = PrecomputedVectors(vectors=torch.randn(5, d_code))
    model = FusionModel(sasrec=sasrec, code_source=src)

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-3,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )

    groups = trainer.optimizer.param_groups
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.0
    assert groups[1]["weight_decay"] == 0.0
    code_param_ids = {id(p) for p in groups[0]["params"]}
    expected_code = {id(model.code_proj.weight), id(model.code_proj.bias)}
    assert code_param_ids == expected_code
    other_param_ids = {id(p) for p in groups[1]["params"]}
    expected_other = {id(p) for p in loss_fn.parameters() if p.requires_grad}
    assert other_param_ids == expected_other


def test_fusion_optimizer_code_group_membership_film(tmp_path):
    """In ``fusion_mode='film'`` the Adam code group has the expected membership."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="film")

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-3,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )

    groups = trainer.optimizer.param_groups
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.0
    assert groups[1]["weight_decay"] == 0.0

    code_param_ids = {id(p) for p in groups[0]["params"]}
    expected_code = (
        {id(p) for p in model.film_scale.parameters()}
        | {id(p) for p in model.film_shift.parameters()}
        | {id(p) for p in model.code_source.parameters() if p.requires_grad}
    )
    assert code_param_ids == expected_code, (
        "film mode: code-group должна содержать film_scale + film_shift + "
        "code_source.parameters() (requires_grad=True), и НЕ должна содержать "
        "frozen code_proj.{weight,bias}"
    )
    frozen_code_proj_ids = {id(model.code_proj.weight), id(model.code_proj.bias)}
    assert code_param_ids.isdisjoint(frozen_code_proj_ids), (
        "film mode: frozen code_proj.{weight,bias} протёк в code-group Adam"
    )
    sasrec_ids = {id(p) for p in model.sasrec.parameters()}
    other_param_ids = {id(p) for p in groups[1]["params"]}
    assert sasrec_ids.isdisjoint(code_param_ids)
    assert sasrec_ids.isdisjoint(other_param_ids)


def test_fusion_optimizer_code_group_membership_gated(tmp_path):
    """In ``fusion_mode='gated'`` the Adam code group has the expected membership."""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(sasrec=sasrec, code_source=src, fusion_mode="gated")

    assert model.code_proj.weight.requires_grad
    assert model.code_proj.bias.requires_grad

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-3,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )

    groups = trainer.optimizer.param_groups
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.0
    assert groups[1]["weight_decay"] == 0.0

    code_param_ids = {id(p) for p in groups[0]["params"]}
    expected_code = (
        {id(p) for p in model.code_proj.parameters()}
        | {id(p) for p in model.gate_proj.parameters()}
        | {id(p) for p in model.code_source.parameters() if p.requires_grad}
    )
    assert code_param_ids == expected_code, (
        "gated mode: code-group должна содержать code_proj + gate_proj + "
        "code_source.parameters()"
    )
    sasrec_ids = {id(p) for p in model.sasrec.parameters()}
    other_param_ids = {id(p) for p in groups[1]["params"]}
    assert sasrec_ids.isdisjoint(code_param_ids)
    assert sasrec_ids.isdisjoint(other_param_ids)


def test_fusion_code_wd_zero_defeats_weight_decay_attractor(tmp_path):
    """Regression guard for the stage-2 motivation: with ``cfg.weight_decay``"""
    torch.manual_seed(0)
    sasrec = _make_sasrec_id(n_items=30, max_seq_len=8, d_model=16)
    src = LearnableHierarchicalCodes(D=4, K=8, d_code=5)
    model = FusionModel(sasrec=sasrec, code_source=src, warm_start=True)

    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.sasrec.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    cfg = TrainerConfig(
        epochs=1,
        lr=1e-2,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
        eval_every=0,
        early_stopping_patience=1,
        tuning_metric="loss",
        log_every=10_000,
    )
    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        eval_fn=lambda _m: {"loss": 0.0},
        cfg=cfg,
        save_dir=tmp_path,
        device=torch.device("cpu"),
        writer=None,
        code_weight_decay=0.0,
    )

    batch = {
        "items": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long),
        "positives": torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),
        "lengths": torch.tensor([3, 3], dtype=torch.long),
        "codes": torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long),
    }
    assert model.code_proj.weight.norm().item() == 0.0
    for _ in range(20):
        trainer._train_step(batch)
    post = model.code_proj.weight.norm().item()
    assert post > 1e-3, (
        f"code_proj.weight stayed pinned near zero (norm={post:.3e}) — "
        "weight_decay attractor likely reintroduced on the code group"
    )
