"""Tests for the TIGER-style RQ-VAE modules."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from research.tiger.encoder import MLP
from research.tiger.extract import append_dedup_token, package_codes_no_dedup
from research.tiger.loss import aggregate_loss
from research.tiger.quantize import Quantize, QuantizeForwardMode
from research.tiger.tiger_rqvae import TigerRQVAE




def test_mlp_shapes():
    m = MLP(input_dim=64, hidden_dims=[32, 16], out_dim=8)
    x = torch.randn(20, 64)
    out = m(x)
    assert out.shape == (20, 8)


def test_mlp_normalize():
    m = MLP(input_dim=10, hidden_dims=[8], out_dim=4, normalize=True)
    x = torch.randn(50, 10)
    out = m(x)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_mlp_rejects_wrong_input():
    m = MLP(input_dim=8, hidden_dims=[4], out_dim=2)
    with pytest.raises(AssertionError, match="input_dim"):
        m(torch.randn(5, 16))




def test_quantize_ste_forward():
    torch.manual_seed(0)
    q = Quantize(embed_dim=8, n_embed=16, forward_mode=QuantizeForwardMode.STE)
    x = torch.randn(24, 8)
    out = q(x)
    assert out.embeddings.shape == (24, 8)
    assert out.ids.shape == (24,)
    assert int(out.ids.min()) >= 0
    assert int(out.ids.max()) < 16


def test_quantize_kmeans_initted_after_first_forward():
    torch.manual_seed(1)
    q = Quantize(embed_dim=8, n_embed=8, do_kmeans_init=True)
    assert not bool(q._kmeans_initted.item())
    x = torch.randn(64, 8)
    q(x)
    assert bool(q._kmeans_initted.item())


def test_quantize_loss_zero_when_x_in_codebook():
    """When ``x`` matches a centroid, loss tends to 0."""
    torch.manual_seed(2)
    q = Quantize(embed_dim=4, n_embed=8, forward_mode=QuantizeForwardMode.STE,
                 do_kmeans_init=False, commitment_weight=0.25)
    cb = q.embedding.weight.detach().clone()
    x = cb[3:4].repeat(10, 1)
    out = q(x)
    assert torch.allclose(out.loss, torch.zeros_like(out.loss), atol=1e-6)


def test_quantize_gumbel_softmax_eval_uses_argmin():
    """In eval mode both Gumbel and STE produce the same ``emb_out`` (argmin)."""
    torch.manual_seed(3)
    q_ste = Quantize(embed_dim=4, n_embed=8, forward_mode=QuantizeForwardMode.STE,
                     do_kmeans_init=False)
    q_g = Quantize(embed_dim=4, n_embed=8, forward_mode=QuantizeForwardMode.GUMBEL_SOFTMAX,
                   do_kmeans_init=False)
    q_g.embedding.load_state_dict(q_ste.embedding.state_dict())
    x = torch.randn(20, 4)
    q_ste.eval(); q_g.eval()
    o_ste = q_ste(x)
    o_g = q_g(x)
    assert torch.equal(o_ste.ids, o_g.ids)
    assert torch.allclose(o_ste.embeddings, o_g.embeddings)


def test_quantize_rotation_trick_runs():
    torch.manual_seed(4)
    q = Quantize(embed_dim=8, n_embed=16, forward_mode=QuantizeForwardMode.ROTATION_TRICK,
                 do_kmeans_init=False)
    x = torch.randn(20, 8, requires_grad=True)
    out = q(x)
    assert out.embeddings.shape == (20, 8)
    out.embeddings.sum().backward()
    assert x.grad is not None
    assert x.grad.abs().sum() > 0




def _make_tiger(input_dim: int = 16, embed_dim: int = 8, D: int = 3, K: int = 16) -> TigerRQVAE:
    torch.manual_seed(0)
    return TigerRQVAE(
        input_dim=input_dim,
        embed_dim=embed_dim,
        hidden_dims=[12],
        codebook_size=K,
        n_layers=D,
        forward_mode=QuantizeForwardMode.STE,
    )


def test_tiger_forward_shapes():
    m = _make_tiger(input_dim=16, embed_dim=8, D=3, K=16)
    x = torch.randn(10, 16)
    out = m(x)
    assert out.z_encoded.shape == (10, 8)
    assert out.z_q_latent.shape == (10, 8)
    assert out.x_hat.shape == (10, 16)
    assert out.codes.shape == (10, 3)
    assert len(out.quantized_per_level) == 3
    assert len(out.residuals_per_level) == 4
    assert len(out.quantize_loss_per_level) == 3


def test_tiger_per_level_K_list():
    torch.manual_seed(1)
    m = TigerRQVAE(
        input_dim=12, embed_dim=6, hidden_dims=[8],
        codebook_size=[8, 16, 4], n_layers=3, forward_mode=QuantizeForwardMode.STE,
    )
    assert m.Ks == [8, 16, 4]
    x = torch.randn(20, 12)
    out = m(x)
    for d, k in enumerate([8, 16, 4]):
        assert int(out.codes[:, d].max()) < k


def test_tiger_reconstruct_from_codes_matches_forward_in_eval():
    """In eval mode ``reconstruct_from_codes(codes) == forward(x).x_hat``."""
    torch.manual_seed(2)
    m = _make_tiger(input_dim=12, embed_dim=6, D=2, K=8)
    x = torch.randn(15, 12)
    m.eval()
    with torch.no_grad():
        out = m(x)
        x_hat_via_codes = m.reconstruct_from_codes(out.codes)
    assert torch.allclose(out.x_hat, x_hat_via_codes, atol=1e-5)


def test_tiger_get_codes_does_not_change_training_state():
    m = _make_tiger(input_dim=8, embed_dim=4, D=2, K=4)
    m.train()
    assert m.training
    _ = m.get_codes(torch.randn(10, 8))
    assert m.training


def test_tiger_loss_aggregates():
    m = _make_tiger()
    x = torch.randn(8, 16)
    m.train()
    out = m(x)
    comp = aggregate_loss(out.x_hat, x, out.quantize_loss_per_level)
    assert comp.total.dim() == 0
    assert comp.reconstruction.dim() == 0
    assert comp.quantize_total.dim() == 0
    comp.total.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    assert has_grad


def test_tiger_short_training_reduces_recon():
    """After 30 SGD steps recon must drop noticeably."""
    torch.manual_seed(3)
    m = _make_tiger(input_dim=12, embed_dim=6, D=3, K=8)
    x = torch.randn(64, 12)
    optim = torch.optim.Adam(m.parameters(), lr=1e-2)
    m.train()
    out0 = m(x)
    rec0 = ((out0.x_hat - x) ** 2).mean().item()
    for _ in range(30):
        optim.zero_grad(set_to_none=True)
        out = m(x)
        comp = aggregate_loss(out.x_hat, x, out.quantize_loss_per_level)
        comp.total.backward()
        optim.step()
    out_f = m(x)
    rec_f = ((out_f.x_hat - x) ** 2).mean().item()
    assert rec_f < rec0, f"recon did not improve: {rec0} → {rec_f}"




def test_dedup_no_collisions_keeps_zeros():
    codes = np.array([[1, 1], [2, 2], [3, 3]], dtype=np.int64)
    item_ids = np.array([10, 20, 30], dtype=np.int64)
    ec = append_dedup_token(codes, item_ids)
    assert ec.codes.shape == (3, 3)
    assert (ec.codes[:, -1] == 0).all()
    assert ec.n_collisions == 0
    assert ec.n_unique_full_codes == 3


def test_dedup_collisions_get_increasing_token():
    codes = np.array([[5, 5], [5, 5], [5, 5], [9, 9]], dtype=np.int64)
    item_ids = np.array([1, 2, 3, 4], dtype=np.int64)
    ec = append_dedup_token(codes, item_ids)
    last = ec.codes[:, -1]
    assert last.tolist() == [0, 1, 2, 0]
    assert ec.n_collisions == 2
    assert ec.max_dedup_used == 2
    assert ec.n_unique_full_codes == 2


def test_dedup_respects_item_id_order_not_array_order():
    """If items are not sorted by item_id, dedup still proceeds by item_id."""
    codes = np.array([[7, 7], [7, 7]], dtype=np.int64)
    item_ids = np.array([100, 5], dtype=np.int64)
    ec = append_dedup_token(codes, item_ids)
    assert ec.codes[1, -1] == 0
    assert ec.codes[0, -1] == 1


def test_dedup_raises_when_too_many_collisions():
    codes = np.zeros((5, 2), dtype=np.int64)
    item_ids = np.arange(5, dtype=np.int64)
    with pytest.raises(RuntimeError, match="max_dedup"):
        append_dedup_token(codes, item_ids, max_dedup=2)




def test_package_no_dedup_keeps_original_shape_and_counts():
    codes = np.array([[1, 1], [1, 1], [2, 2]], dtype=np.int64)
    ids = np.array([10, 20, 30], dtype=np.int64)
    ec = package_codes_no_dedup(codes, ids)
    assert ec.codes.shape == (3, 2)
    assert ec.has_dedup_token is False
    assert ec.n_unique_full_codes == 2
    assert ec.max_dedup_used == 0


def test_package_no_dedup_zero_collisions_when_unique():
    codes = np.eye(4, dtype=np.int64)
    ids = np.arange(4, dtype=np.int64)
    ec = package_codes_no_dedup(codes, ids)
    assert ec.n_unique_full_codes == 4
    assert ec.has_dedup_token is False




def test_user_dataset_loads_real_source_run_if_available():
    """Smoke test on canonical ``sasrec_content_seed42_mean`` (if the artefact is present)."""
    from src.data import USER_VECTORS_DIR

    src = USER_VECTORS_DIR / "sasrec_content_seed42_mean"
    if not src.exists():
        pytest.skip(f"source not present: {src}")
    from research.tiger.dataset import load_user_splits

    splits = load_user_splits("sasrec_content_seed42_mean")
    assert "train" in splits
    train = splits["train"]
    assert train.vecs.ndim == 2
    assert train.vecs.shape[0] == train.user_ids.shape[0]
    assert train.vecs.shape[1] == 64


def test_user_dataset_rejects_missing_source(tmp_path, monkeypatch):
    """A missing source_run must produce a clear error."""
    from research.tiger import dataset as ds_mod

    monkeypatch.setattr(ds_mod, "USER_VECTORS_DIR", tmp_path)
    with pytest.raises(AssertionError, match="source vectors not found"):
        ds_mod.load_user_splits("definitely_does_not_exist_xyz")


def test_user_dataset_torch_wrapper_shapes():
    from research.tiger.dataset import UserVectorDataset

    vecs = np.random.RandomState(0).randn(10, 8).astype(np.float32)
    ids = np.arange(10, dtype=np.int64)
    ds = UserVectorDataset(vecs, ids)
    assert len(ds) == 10
    assert ds[3].shape == (8,)
    assert ds[0].dtype == torch.float32
