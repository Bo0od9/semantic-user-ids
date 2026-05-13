from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.metrics import (
    Ranked,
    Targets,
    gini_at_k,
    intra_list_diversity_at_k,
    item_coverage_at_k,
    long_tail_recall_at_k,
    novelty_at_k,
    popularity_quantile_mask,
)




def test_popularity_quantile_mask_bottom_quartile():
    pop = np.array([10, 1, 5, 2, 7, 3, 9, 4], dtype=np.int64)
    mask = popularity_quantile_mask(pop, q_low=0.0, q_high=0.25)
    assert mask.sum() == 2
    assert mask[1] and mask[3]
    assert not mask[0] and not mask[2]


def test_popularity_quantile_mask_invalid_range():
    import pytest
    pop = np.array([1, 2, 3], dtype=np.int64)
    with pytest.raises(ValueError):
        popularity_quantile_mask(pop, q_low=0.5, q_high=0.4)
    with pytest.raises(ValueError):
        popularity_quantile_mask(pop, q_low=-0.1, q_high=0.5)
    with pytest.raises(ValueError):
        popularity_quantile_mask(pop, q_low=0.0, q_high=1.5)




def _make_ranked_targets(n_items: int = 10, top_M: int = 5) -> tuple[Ranked, Targets]:
    """Two users; each has top-M ranked items, single positive target."""
    user_ids = torch.tensor([0, 1], dtype=torch.long)
    item_ids = torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [5, 6, 7, 8, 9],
        ],
        dtype=torch.long,
    )
    scores = torch.tensor(
        [[5.0, 4.0, 3.0, 2.0, 1.0]] * 2, dtype=torch.float32
    )
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=n_items)
    targets = Targets(
        user_ids=user_ids.clone(),
        item_ids=[
            torch.tensor([0], dtype=torch.long),
            torch.tensor([8], dtype=torch.long),
        ],
    )
    return ranked, targets




def test_long_tail_recall_only_counts_tail_targets():
    ranked, targets = _make_ranked_targets()
    is_tail = np.array([1] * 5 + [0] * 5, dtype=bool)
    out = long_tail_recall_at_k(ranked, targets, is_tail, ks=[5])
    assert abs(out[5] - 0.5) < 1e-6


def test_long_tail_recall_zero_when_no_tail_targets():
    ranked, targets = _make_ranked_targets()
    is_tail = np.zeros(10, dtype=bool)
    out = long_tail_recall_at_k(ranked, targets, is_tail, ks=[5])
    assert out[5] == 0.0




def test_item_coverage_full_catalog_is_one():
    user_ids = torch.tensor([0], dtype=torch.long)
    item_ids = torch.arange(10, dtype=torch.long)[None, :]
    scores = torch.arange(10, 0, -1, dtype=torch.float32)[None, :]
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=10)
    out = item_coverage_at_k(ranked, ks=[10])
    assert out[10] == 1.0


def test_item_coverage_two_users_no_overlap():
    ranked, _ = _make_ranked_targets(n_items=10, top_M=5)
    out = item_coverage_at_k(ranked, ks=[5])
    assert out[5] == 1.0


def test_item_coverage_partial():
    user_ids = torch.tensor([0, 1], dtype=torch.long)
    item_ids = torch.tensor([[0, 1, 2], [0, 1, 3]], dtype=torch.long)
    scores = torch.tensor([[3.0, 2.0, 1.0]] * 2, dtype=torch.float32)
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=10)
    out = item_coverage_at_k(ranked, ks=[3])
    assert out[3] == 0.4




def test_novelty_pure_pop_is_low():
    """Recommending highly-popular items gives a low novelty score."""
    user_ids = torch.tensor([0], dtype=torch.long)
    item_ids = torch.tensor([[0, 1]], dtype=torch.long)
    scores = torch.tensor([[2.0, 1.0]], dtype=torch.float32)
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=5)
    pop = np.array([1000, 999, 1, 1, 1], dtype=np.int64)
    out_pop = novelty_at_k(ranked, pop, ks=[2])
    item_ids2 = torch.tensor([[2, 3]], dtype=torch.long)
    ranked2 = Ranked(user_ids=user_ids, item_ids=item_ids2, scores=scores, num_item_ids=5)
    out_tail = novelty_at_k(ranked2, pop, ks=[2])
    assert out_tail[2] > out_pop[2], (out_pop, out_tail)


def test_novelty_zero_pop_handles_log_correctly():
    """log(0) is undefined; we add 1 for safety. Items with pop=0 get -log10(1) = 0 contribution."""
    user_ids = torch.tensor([0], dtype=torch.long)
    item_ids = torch.tensor([[0]], dtype=torch.long)
    scores = torch.tensor([[1.0]], dtype=torch.float32)
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=3)
    pop = np.array([0, 100, 1000], dtype=np.int64)
    out = novelty_at_k(ranked, pop, ks=[1])
    assert abs(out[1] - 0.0) < 1e-6




def test_intra_list_diversity_identical_items_zero():
    """Top-K all pointing at the same embedding → diversity = 0."""
    user_ids = torch.tensor([0], dtype=torch.long)
    item_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
    scores = torch.tensor([[3.0, 2.0, 1.0]], dtype=torch.float32)
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=3)
    emb = np.tile(np.array([1.0, 0.0], dtype=np.float32), (3, 1))
    out = intra_list_diversity_at_k(ranked, emb, ks=[3])
    assert abs(out[3] - 0.0) < 1e-5


def test_intra_list_diversity_orthogonal_items_one():
    """Top-K all orthogonal → diversity ≈ 1."""
    user_ids = torch.tensor([0], dtype=torch.long)
    item_ids = torch.tensor([[0, 1]], dtype=torch.long)
    scores = torch.tensor([[2.0, 1.0]], dtype=torch.float32)
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=2)
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    out = intra_list_diversity_at_k(ranked, emb, ks=[2])
    assert abs(out[2] - 1.0) < 1e-5


def test_intra_list_diversity_k_lt_2_zero():
    user_ids = torch.tensor([0], dtype=torch.long)
    item_ids = torch.tensor([[0]], dtype=torch.long)
    scores = torch.tensor([[1.0]], dtype=torch.float32)
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=2)
    emb = np.eye(2, dtype=np.float32)
    out = intra_list_diversity_at_k(ranked, emb, ks=[1])
    assert out[1] == 0.0




def test_gini_uniform_recommendations_near_zero():
    """Each item recommended exactly once → very uniform → Gini close to 0"""
    n_users = 5
    n_items = 5
    user_ids = torch.arange(n_users, dtype=torch.long)
    item_ids = torch.arange(n_users, dtype=torch.long).unsqueeze(1)
    scores = torch.ones(n_users, 1, dtype=torch.float32)
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=n_items)
    out = gini_at_k(ranked, ks=[1])
    assert abs(out[1]) < 1e-5


def test_gini_concentrated_recommendations_high():
    """All users recommended same item → concentrated → high Gini."""
    n_users = 5
    n_items = 5
    user_ids = torch.arange(n_users, dtype=torch.long)
    item_ids = torch.zeros(n_users, 1, dtype=torch.long)
    scores = torch.ones(n_users, 1, dtype=torch.float32)
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids, scores=scores, num_item_ids=n_items)
    out = gini_at_k(ranked, ks=[1])
    assert abs(out[1] - 0.8) < 1e-5




def test_all_metrics_runnable_together():
    """End-to-end smoke: compute all 5 metrics on the synthetic 2-user setup."""
    ranked, targets = _make_ranked_targets(n_items=10, top_M=5)
    pop = np.array([100, 50, 30, 20, 15, 10, 5, 3, 2, 1], dtype=np.int64)
    is_tail = popularity_quantile_mask(pop, 0.0, 0.5)
    emb = np.random.RandomState(42).randn(10, 8).astype(np.float32)
    ks = [3, 5]
    a = long_tail_recall_at_k(ranked, targets, is_tail, ks=ks)
    b = item_coverage_at_k(ranked, ks=ks)
    c = novelty_at_k(ranked, pop, ks=ks)
    d = intra_list_diversity_at_k(ranked, emb, ks=ks)
    e = gini_at_k(ranked, ks=ks)
    for k in ks:
        for d_metric, name in [(a, "tail"), (b, "cov"), (c, "nov"), (d, "div"), (e, "gini")]:
            assert k in d_metric, f"{name} missing key {k}"
            assert isinstance(d_metric[k], float), f"{name}@{k} not float"
