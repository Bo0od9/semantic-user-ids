from __future__ import annotations

import numpy as np
import pytest
import torch

from src.codemf.collate import collate_codemf_eval, collate_codemf_train
from src.codemf.dataset import CodeMFEvalDataset, CodeMFTrainDataset
from src.codemf.model import CodeOnlyMF
from src.sasrec.loss import SampledSoftmaxLoss


def _make_model(n_items=30, d_model=16, D=4, K=8, init_range=0.02):
    torch.manual_seed(0)
    return CodeOnlyMF(n_items=n_items, d_model=d_model, D=D, K=K, init_range=init_range)




def test_user_vector_matches_manual_sum():
    model = _make_model(n_items=30, d_model=16, D=4, K=8)
    codes = torch.tensor([[1, 2, 3, 4], [0, 5, 6, 7]], dtype=torch.long)
    z = model.user_vector(codes)
    assert z.shape == (2, 16)
    expected_0 = (
        model.tables[0].weight[1]
        + model.tables[1].weight[2]
        + model.tables[2].weight[3]
        + model.tables[3].weight[4]
    )
    expected_1 = (
        model.tables[0].weight[0]
        + model.tables[1].weight[5]
        + model.tables[2].weight[6]
        + model.tables[3].weight[7]
    )
    assert torch.allclose(z[0], expected_0, atol=1e-6)
    assert torch.allclose(z[1], expected_1, atol=1e-6)


def test_user_vector_rejects_wrong_D():
    model = _make_model(D=4)
    codes = torch.tensor([[1, 2, 3]], dtype=torch.long)
    with pytest.raises(AssertionError):
        model.user_vector(codes)




def test_forward_broadcasts_z_u_across_valid_positions():
    model = _make_model(n_items=30, d_model=16, D=4, K=8)
    model.eval()

    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)
    lengths = torch.tensor([3, 2], dtype=torch.long)

    with torch.no_grad():
        h, mask = model(codes, lengths)
        z = model.user_vector(codes)

    assert h.shape == (2, 3, 16)
    assert mask.shape == (2, 3)
    assert mask.tolist() == [[True, True, True], [True, True, False]]

    for b in range(2):
        for t in range(int(lengths[b].item())):
            assert torch.allclose(h[b, t], z[b], atol=1e-6)
    assert torch.allclose(h[1, 2], torch.zeros(16), atol=1e-6)


def test_forward_empty_history_is_safe():
    """Length 0 for one of the users does not break forward."""
    model = _make_model()
    model.eval()
    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)
    lengths = torch.tensor([2, 0], dtype=torch.long)
    with torch.no_grad():
        h, mask = model(codes, lengths)
    assert h.shape == (2, 2, 16)
    assert torch.allclose(h[1], torch.zeros(2, 16), atol=1e-6)
    assert mask[1].tolist() == [False, False]




def test_item_matrix_is_trainable_and_not_normalized():
    model = _make_model(n_items=30, d_model=16)
    mat = model.item_matrix()
    assert mat.shape == (30, 16)
    norms = torch.norm(mat, dim=-1)
    assert not torch.allclose(norms, torch.ones_like(norms), atol=1e-3)


def test_item_matrix_rows_match_item_encoder_forward():
    model = _make_model(n_items=30, d_model=16)
    model.eval()
    ids = torch.tensor([0, 5, 17], dtype=torch.long)
    with torch.no_grad():
        emb_fw = model.item_encoder(ids)
        mat = model.item_matrix()
    for k, dense in enumerate(ids.tolist()):
        assert torch.allclose(emb_fw[k], mat[dense], atol=1e-7)




def test_optim_step_updates_tables_and_items():
    model = _make_model(n_items=30, d_model=16, D=4, K=8)
    tables_snap = [t.weight.detach().clone() for t in model.tables]
    items_snap = model.item_encoder.emb.weight.detach().clone()

    opt = torch.optim.Adam(list(model.parameters()), lr=1e-1)

    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    positives = torch.tensor([5, 6, 7, 8], dtype=torch.long)

    for _ in range(3):
        z = model.user_vector(codes)
        z_per_pos = z.repeat_interleave(lengths, dim=0)
        v = model.item_encoder(positives)
        loss = (z_per_pos - v).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert any(
        not torch.equal(t.weight, s) for t, s in zip(model.tables, tables_snap, strict=True)
    ), "code tables did not update"
    assert not torch.equal(model.item_encoder.emb.weight, items_snap), (
        "item embeddings did not update"
    )


def test_sampled_softmax_loss_backward_goes_through_codemf():
    """Integration test: ``SampledSoftmaxLoss`` works on top of CodeOnlyMF."""
    torch.manual_seed(1)
    n_items = 30
    model = _make_model(n_items=n_items, d_model=16, D=4, K=8)

    pop = torch.arange(1, n_items + 1).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.item_encoder,
        n_items=n_items,
        popularity=pop,
        n_uniform=16,
    )

    codes = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.long)
    positives = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long)
    lengths = torch.tensor([3, 3], dtype=torch.long)

    model.train()
    h, mask = model(codes, lengths)
    loss = loss_fn(h, mask, positives)
    assert torch.isfinite(loss)
    loss.backward()

    for table in model.tables:
        assert table.weight.grad is not None
        assert table.weight.grad.abs().sum().item() > 0.0
    assert model.item_encoder.emb.weight.grad is not None
    assert loss_fn.log_tau.grad is not None


def test_loss_fn_does_not_duplicate_item_encoder_params():
    """``SampledSoftmaxLoss`` stores ``item_encoder`` via a non-registered wrapper."""
    model = _make_model(n_items=30, d_model=16)
    pop = torch.arange(1, 31).long()
    loss_fn = SampledSoftmaxLoss(
        item_encoder=model.item_encoder,
        n_items=30,
        popularity=pop,
        n_uniform=16,
    )
    all_params = list(model.parameters()) + list(loss_fn.parameters())
    ids = [id(p) for p in all_params]
    assert len(ids) == len(set(ids)), "duplicate parameter in Adam's param group"




def test_codemf_train_dataset_drops_users_without_codes():
    sequences = {
        10: np.array([1, 2, 3], dtype=np.int64),
        11: np.array([4, 5], dtype=np.int64),
        12: np.array([6, 7, 8], dtype=np.int64),
    }
    user_codes = {
        10: np.array([0, 1, 2, 3], dtype=np.int64),
        12: np.array([4, 5, 6, 7], dtype=np.int64),
    }
    ds = CodeMFTrainDataset(
        sequences=sequences, user_codes=user_codes, max_seq_len=8, min_len=2
    )
    assert len(ds) == 2
    assert set(s["uid"] for s in ds) == {10, 12}


def test_codemf_train_dataset_yields_positives_without_items():
    sequences = {10: np.array([3, 4, 5, 6], dtype=np.int64)}
    user_codes = {10: np.array([1, 2, 3, 4], dtype=np.int64)}
    ds = CodeMFTrainDataset(
        sequences=sequences, user_codes=user_codes, max_seq_len=8, min_len=2
    )
    sample = ds[0]
    assert np.array_equal(sample["positives"], np.array([4, 5, 6]))
    assert np.array_equal(sample["codes"], user_codes[10])
    assert "items" not in sample


def test_collate_codemf_train_stacks_codes_and_positives():
    batch = [
        {
            "uid": 10,
            "positives": np.array([4, 5, 6], dtype=np.int64),
            "codes": np.array([1, 2, 3, 4], dtype=np.int64),
        },
        {
            "uid": 11,
            "positives": np.array([2], dtype=np.int64),
            "codes": np.array([5, 6, 7, 0], dtype=np.int64),
        },
    ]
    out = collate_codemf_train(batch)
    assert out["positives"].tolist() == [4, 5, 6, 2]
    assert out["lengths"].tolist() == [3, 1]
    assert out["uids"].tolist() == [10, 11]
    assert out["codes"].tolist() == [[1, 2, 3, 4], [5, 6, 7, 0]]
    assert out["codes"].dtype == torch.int64


def test_collate_codemf_eval_stacks_codes():
    batch = [
        {"uid": 10, "codes": np.array([1, 2, 3, 4], dtype=np.int64)},
        {"uid": 11, "codes": np.array([5, 6, 7, 0], dtype=np.int64)},
    ]
    out = collate_codemf_eval(batch)
    assert out["uids"].tolist() == [10, 11]
    assert out["codes"].tolist() == [[1, 2, 3, 4], [5, 6, 7, 0]]


def test_codemf_eval_dataset_sorts_users_and_filters():
    user_codes = {
        30: np.array([0, 0, 0, 0], dtype=np.int64),
        10: np.array([1, 1, 1, 1], dtype=np.int64),
        20: np.array([2, 2, 2, 2], dtype=np.int64),
    }
    ds = CodeMFEvalDataset(user_codes=user_codes, user_ids_filter={10, 30})
    assert [s["uid"] for s in ds] == [10, 30]
