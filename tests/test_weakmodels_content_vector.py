from __future__ import annotations

import numpy as np
import pytest
import torch

from src.weakmodels.dataset import WeakTrainDataset, collate_weak_train
from src.weakmodels.models import (
    NeuMFModel,
    _ContentVectorSource,
    _make_code_source,
    build_model,
)


_DOT_PRODUCT_ARCHS = ("bprmf", "fpmc", "twotower", "mlpranker", "sasrec_gated_prefix")


def _make_flat_batch(B: int, L: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (items_flat, lengths) compatible with create_masked_tensor."""
    lengths = torch.full((B,), L, dtype=torch.long)
    items_flat = torch.arange(B * L, dtype=torch.long) % 20
    return items_flat, lengths


@pytest.mark.parametrize("arch", _DOT_PRODUCT_ARCHS)
def test_content_vector_forward_shape_dot_product_family(arch: str) -> None:
    n_items, n_users, d_model, d_content = 20, 8, 8, 16
    B, L = 4, 5
    torch.manual_seed(0)
    model = build_model(
        name=arch,
        n_items=n_items,
        n_users=n_users,
        d_model=d_model,
        code_kind="content_vector",
        code_D=0,
        code_K=0,
        code_K_per_level=None,
        d_content=d_content,
    )
    items_flat, lengths = _make_flat_batch(B, L)
    user_idx = torch.arange(B, dtype=torch.long)
    codes = torch.randn(B, d_content, dtype=torch.float32)

    hidden, mask = model(items_flat, lengths, user_idx, codes)

    assert hidden.shape == (B, L, d_model), (
        f"{arch}: hidden shape {tuple(hidden.shape)} != ({B}, {L}, {d_model})"
    )
    assert mask.shape == (B, L), (
        f"{arch}: mask shape {tuple(mask.shape)} != ({B}, {L})"
    )
    assert mask.all(), f"{arch}: all positions should be valid (lengths==L)"
    assert torch.isfinite(hidden).all(), f"{arch}: non-finite hidden values"


def test_content_vector_forward_shape_neumf() -> None:
    n_items, n_users, d_model, d_content = 20, 8, 8, 16
    B, M = 4, 3
    torch.manual_seed(0)
    model = build_model(
        name="neumf",
        n_items=n_items,
        n_users=n_users,
        d_model=d_model,
        code_kind="content_vector",
        code_D=0,
        code_K=0,
        code_K_per_level=None,
        d_content=d_content,
    )
    assert isinstance(model, NeuMFModel)
    user_idx = torch.arange(B, dtype=torch.long)
    item_ids = torch.randint(0, n_items, (B, M), dtype=torch.long)
    codes = torch.randn(B, d_content, dtype=torch.float32)

    logits = model.score(user_idx=user_idx, item_ids=item_ids, codes=codes)

    assert logits.shape == (B, M), (
        f"neumf: logits shape {tuple(logits.shape)} != ({B}, {M})"
    )
    assert torch.isfinite(logits).all()


def test_make_code_source_content_vector_requires_d_content() -> None:
    """``_make_code_source('content_vector', ...)`` must reject ``d_content=None``."""
    with pytest.raises(ValueError, match="d_content"):
        _make_code_source(
            kind="content_vector",
            D=0,
            K=0,
            d_code=8,
            K_per_level=None,
            d_content=None,
        )


def test_content_vector_source_rejects_wrong_shape() -> None:
    src = _ContentVectorSource(d_content=16, d_out=8)
    bad = torch.randn(4, 12)
    with pytest.raises(AssertionError, match="content_vector codes"):
        src(bad)


def test_content_vector_source_returns_correct_shape() -> None:
    """``_ContentVectorSource(d_content=16, d_out=8)`` projects ``(B, 16) -> (B, 8)``."""
    src = _ContentVectorSource(d_content=16, d_out=8)
    out = src(torch.randn(4, 16))
    assert out.shape == (4, 8)
    assert out.dtype == torch.float32


def test_content_vector_dataset_collate_preserves_float_dtype() -> None:
    """When ``user_codes`` carries float vectors, collate keeps float dtype."""
    n_users, seq_len, d_content = 4, 6, 12
    sequences = {
        uid: np.arange(seq_len, dtype=np.int64) + uid
        for uid in range(n_users)
    }
    user_codes = {
        uid: np.random.RandomState(uid).randn(d_content).astype(np.float32)
        for uid in range(n_users)
    }
    user_id_map = {uid: uid for uid in range(n_users)}
    ds = WeakTrainDataset(
        sequences=sequences,
        user_codes=user_codes,
        user_id_map=user_id_map,
        max_seq_len=seq_len,
        min_len=2,
    )
    batch = collate_weak_train([ds[i] for i in range(n_users)])

    assert batch["codes"].dtype == torch.float32
    assert batch["codes"].shape == (n_users, d_content)
    np.testing.assert_allclose(
        batch["codes"][0].numpy(), user_codes[0], rtol=0, atol=0
    )
