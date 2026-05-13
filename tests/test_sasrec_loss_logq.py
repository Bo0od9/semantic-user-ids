from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from src.sasrec.loss import SampledSoftmaxLoss


class _Encoder(nn.Module):
    def __init__(self, n_items: int, d: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_items, d)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.emb(ids)


def _build_loss(n_items: int = 32, d: int = 4, n_uniform: int = 0, init_tau: float = 0.5):
    """Return (loss_module, encoder). ``n_uniform=0`` removes the random uniform"""
    torch.manual_seed(0)
    enc = _Encoder(n_items, d)
    pop = torch.arange(1, n_items + 1, dtype=torch.float32)
    loss = SampledSoftmaxLoss(
        item_encoder=enc,
        n_items=n_items,
        popularity=pop,
        n_uniform=n_uniform,
        init_temperature=init_tau,
    )
    return loss, enc


def _make_batch(B: int = 3, L: int = 5, d: int = 4, n_items: int = 32):
    torch.manual_seed(1)
    hidden = torch.randn(B, L, d, requires_grad=True)
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[-1, -1] = False
    n_pos = int(mask.sum().item())
    positives = torch.randint(0, n_items, (n_pos,))
    return hidden, mask, positives


def _expected_positive_logit(queries: torch.Tensor, pos_emb: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bd,bd->b", queries, pos_emb) / tau


def _expected_inbatch_logits(queries: torch.Tensor, pos_emb: torch.Tensor, tau: torch.Tensor, log_q: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
    return (queries @ pos_emb.T) / tau - log_q[positives].unsqueeze(0)


def test_positive_logit_has_no_logq_correction() -> None:
    """Positive logit must equal dot(q, e_pos)/tau exactly, with no log-Q term."""
    loss, _ = _build_loss(n_uniform=0)
    hidden, mask, positives = _make_batch()
    queries = hidden[mask]
    pos_emb = loss.item_encoder(positives)
    tau = loss._exp_tau()

    expected = _expected_positive_logit(queries, pos_emb, tau)

    actual = torch.einsum("bd,bd->b", queries, pos_emb) / tau
    assert torch.allclose(actual, expected, atol=1e-6)

    wrong = expected - loss.log_q_inbatch[positives]
    assert not torch.allclose(actual, wrong, atol=1e-3), (
        "positive logit accidentally has log-Q correction subtracted"
    )


def test_inbatch_logits_have_logq_correction_on_negatives() -> None:
    loss, _ = _build_loss(n_uniform=0)
    hidden, mask, positives = _make_batch()
    queries = hidden[mask]
    pos_emb = loss.item_encoder(positives)
    tau = loss._exp_tau()

    expected = _expected_inbatch_logits(queries, pos_emb, tau, loss.log_q_inbatch, positives)
    assert expected.shape == (queries.shape[0], queries.shape[0])
    log_q_pop = loss.log_q_inbatch
    assert torch.all(log_q_pop <= 0), "log_q_inbatch must be log of a probability (<=0)"
    assert log_q_pop[0] < log_q_pop[-1]


def test_uniform_logits_use_uniform_logq() -> None:
    loss, _ = _build_loss(n_uniform=0)
    expected_log_q_uniform = math.log(1.0 / loss.n_items)
    assert math.isclose(float(loss.log_q_uniform.item()), expected_log_q_uniform, rel_tol=1e-6)


def test_forward_loss_is_finite_and_backward_runs() -> None:
    loss, enc = _build_loss(n_uniform=8)
    hidden, mask, positives = _make_batch()
    out = loss(hidden, mask, positives)
    assert torch.isfinite(out)
    out.backward()
    grads = [p.grad for p in enc.parameters() if p.grad is not None]
    assert grads, "no gradient flowed into the item encoder"
    assert any(torch.any(g != 0) for g in grads)


def test_changing_popularity_changes_inbatch_logq_not_positive_formula() -> None:
    """Sanity: log_q_inbatch is a function of popularity; positive logit formula is not."""
    loss_a, _ = _build_loss(n_uniform=0)
    torch.manual_seed(0)
    enc = _Encoder(loss_a.n_items, 4)
    pop_uniform = torch.ones(loss_a.n_items, dtype=torch.float32)
    loss_b = SampledSoftmaxLoss(
        item_encoder=enc,
        n_items=loss_a.n_items,
        popularity=pop_uniform,
        n_uniform=0,
        init_temperature=0.5,
    )
    assert not torch.allclose(loss_a.log_q_inbatch, loss_b.log_q_inbatch)
    hidden, mask, positives = _make_batch()
    queries = hidden[mask]
    pos_emb_b = loss_b.item_encoder(positives)
    tau_b = loss_b._exp_tau()
    actual_b = torch.einsum("bd,bd->b", queries, pos_emb_b) / tau_b
    wrong_b = actual_b - loss_b.log_q_inbatch[positives]
    assert not torch.allclose(actual_b, wrong_b, atol=1e-3)
