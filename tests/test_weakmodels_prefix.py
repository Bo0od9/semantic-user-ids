from __future__ import annotations

import pytest
import torch

from src.codemf.model import CodeOnlyMF
from src.weakmodels.models import (
    BPRMFModel,
    FPMCModel,
    MLPRankerModel,
    NeuMFModel,
    TwoTowerModel,
    _LearnablePrefixSum,
    _make_code_source,
    build_model,
)




def test_prefix_sum_per_level_table_sizes() -> None:
    m = _LearnablePrefixSum(D=3, K_per_level=(17, 126, 576), d_code=8)
    sizes = [t.weight.shape for t in m.tables]
    assert sizes == [torch.Size([17, 8]), torch.Size([126, 8]), torch.Size([576, 8])]


def test_prefix_sum_forward_shape_and_grad() -> None:
    m = _LearnablePrefixSum(D=2, K_per_level=(5, 11), d_code=4)
    codes = torch.tensor([[0, 0], [1, 5], [4, 10], [2, 7]], dtype=torch.long)
    out = m(codes)
    assert out.shape == (4, 4)
    out.sum().backward()
    for d, max_idx in ((0, 5), (1, 11)):
        g = m.tables[d].weight.grad
        assert g is not None
        assert g.shape == (max_idx, 4)


def test_prefix_sum_rejects_bad_K() -> None:
    with pytest.raises(ValueError):
        _LearnablePrefixSum(D=2, K_per_level=(5,), d_code=4)
    with pytest.raises(ValueError):
        _LearnablePrefixSum(D=2, K_per_level=(5, 1), d_code=4)


def test_make_code_source_dispatch() -> None:
    m_none, dim_none = _make_code_source("none", D=3, K=10, d_code=4)
    assert dim_none == 4
    m_lrn, dim_lrn = _make_code_source("learnable", D=3, K=10, d_code=4)
    assert dim_lrn == 4
    m_prefix, dim_prefix = _make_code_source(
        "prefix_tokens", D=3, K=10, d_code=4, K_per_level=(5, 7, 11)
    )
    assert isinstance(m_prefix, _LearnablePrefixSum)
    assert dim_prefix == 4


def test_make_code_source_prefix_requires_K_per_level() -> None:
    with pytest.raises(ValueError, match="K_per_level"):
        _make_code_source("prefix_tokens", D=2, K=10, d_code=4)




@pytest.mark.parametrize("model_cls", [BPRMFModel, FPMCModel, TwoTowerModel])
def test_weak_model_prefix_tokens_forward(model_cls) -> None:
    K_per_level = (5, 11, 17)
    m = model_cls(
        n_items=20,
        n_users=4,
        d_model=8,
        code_kind="prefix_tokens",
        code_D=3,
        code_K=64,
        code_K_per_level=K_per_level,
    )
    items = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    lengths = torch.tensor([3, 3], dtype=torch.long)
    user_idx = torch.tensor([0, 1], dtype=torch.long)
    codes = torch.tensor([[0, 0, 0], [3, 9, 16]], dtype=torch.long)
    if model_cls is FPMCModel:
        out = m(items, lengths, user_idx, codes)
        if isinstance(out, tuple):
            hidden, mask = out
            assert hidden.shape[2] == 8 if hidden.dim() == 3 else hidden.shape[1] == 8
        else:
            assert out.shape[0] == 2 and out.shape[-1] == 8
    else:
        hidden, mask = m(items, lengths, user_idx, codes)
        assert hidden.shape[0] == 2
        assert hidden.shape[2] == 8


def test_mlpranker_prefix_tokens_forward() -> None:
    K_per_level = (5, 11, 17)
    m = MLPRankerModel(
        n_items=20,
        n_users=4,
        d_model=8,
        code_kind="prefix_tokens",
        code_D=3,
        code_K=64,
        code_K_per_level=K_per_level,
    )
    items = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    lengths = torch.tensor([3, 3], dtype=torch.long)
    user_idx = torch.tensor([0, 1], dtype=torch.long)
    codes = torch.tensor([[0, 0, 0], [3, 9, 16]], dtype=torch.long)
    hidden, _ = m(items, lengths, user_idx, codes)
    assert hidden.shape[2] == 8


def test_neumf_prefix_tokens_forward() -> None:
    K_per_level = (5, 11, 17)
    m = NeuMFModel(
        n_items=20,
        n_users=4,
        d_model=8,
        code_kind="prefix_tokens",
        code_D=3,
        code_K=64,
        code_K_per_level=K_per_level,
    )
    user_idx = torch.tensor([0, 1], dtype=torch.long)
    codes = torch.tensor([[0, 0, 0], [3, 9, 16]], dtype=torch.long)
    item_ids = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
    logits = m.score(user_idx, item_ids, codes)
    assert logits.shape == (2, 3)


def test_build_model_passes_K_per_level() -> None:
    m = build_model(
        name="bprmf",
        n_items=20,
        n_users=4,
        d_model=8,
        code_kind="prefix_tokens",
        code_D=3,
        code_K=64,
        code_K_per_level=(5, 11, 17),
    )
    assert isinstance(m, BPRMFModel)
    table_sizes = [t.weight.shape[0] for t in m.code_source.tables]
    assert table_sizes == [5, 11, 17]




def test_codemf_prefix_tokens_table_sizes() -> None:
    m = CodeOnlyMF(
        n_items=20,
        d_model=8,
        D=3,
        K=64,
        code_kind="prefix_tokens",
        code_K_per_level=(5, 11, 17),
    )
    table_sizes = [t.weight.shape[0] for t in m.tables]
    assert table_sizes == [5, 11, 17]
    assert m.code_K_per_level == (5, 11, 17)


def test_codemf_prefix_tokens_user_vector_shape() -> None:
    m = CodeOnlyMF(
        n_items=20,
        d_model=8,
        D=3,
        K=64,
        code_kind="prefix_tokens",
        code_K_per_level=(5, 11, 17),
    )
    codes = torch.tensor([[0, 0, 0], [4, 10, 16]], dtype=torch.long)
    z = m.user_vector(codes)
    assert z.shape == (2, 8)


def test_codemf_prefix_tokens_requires_K_per_level() -> None:
    with pytest.raises(ValueError, match="code_K_per_level"):
        CodeOnlyMF(
            n_items=20,
            d_model=8,
            D=3,
            K=64,
            code_kind="prefix_tokens",
        )


def test_codemf_back_compat_default_learnable() -> None:
    """Default code_kind='learnable' preserves Sprint 1 behaviour: tables (D, K)."""
    m = CodeOnlyMF(n_items=20, d_model=8, D=3, K=64)
    table_sizes = [t.weight.shape[0] for t in m.tables]
    assert table_sizes == [64, 64, 64]
    assert m.code_kind == "learnable"
