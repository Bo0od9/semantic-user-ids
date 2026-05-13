from __future__ import annotations

import pytest
import torch

from src.baselines.popularity import rank_mostpop
from src.baselines.random_rec import rank_random


def test_mostpop_same_topk_for_all_users():
    pop = torch.tensor([10, 50, 5, 30, 20], dtype=torch.long)
    users = torch.tensor([0, 1, 7], dtype=torch.long)
    ranked = rank_mostpop(pop, users, k=3)
    assert ranked.item_ids.shape == (3, 3)
    for u in range(3):
        assert ranked.item_ids[u].tolist() == [1, 3, 4], ranked.item_ids[u].tolist()


def test_mostpop_tie_breaks_by_item_id_asc():
    pop = torch.tensor([7, 7, 7, 3], dtype=torch.long)
    users = torch.tensor([0], dtype=torch.long)
    ranked = rank_mostpop(pop, users, k=3)
    assert ranked.item_ids[0].tolist() == [0, 1, 2]


def test_mostpop_preserves_int64_precision_above_float32_limit():
    pop = torch.tensor([20_000_000, 20_000_001, 20_000_002], dtype=torch.long)
    users = torch.tensor([0], dtype=torch.long)
    ranked = rank_mostpop(pop, users, k=3)
    assert ranked.item_ids[0].tolist() == [2, 1, 0], ranked.item_ids[0].tolist()


def test_mostpop_k_equals_n_items():
    pop = torch.tensor([10, 50, 5, 30], dtype=torch.long)
    users = torch.tensor([0], dtype=torch.long)
    ranked = rank_mostpop(pop, users, k=4)
    assert ranked.item_ids[0].tolist() == [1, 3, 0, 2]


def test_mostpop_k_greater_than_n_items_asserts():
    pop = torch.tensor([10, 50, 5], dtype=torch.long)
    users = torch.tensor([0], dtype=torch.long)
    with pytest.raises(AssertionError):
        rank_mostpop(pop, users, k=4)


def test_random_k_equals_n_items():
    users = torch.arange(2, dtype=torch.long)
    ranked = rank_random(users, n_items=5, k=5, seed=42)
    for u in range(2):
        assert sorted(ranked.item_ids[u].tolist()) == [0, 1, 2, 3, 4]


def test_random_k_greater_than_n_items_asserts():
    users = torch.arange(2, dtype=torch.long)
    with pytest.raises(AssertionError):
        rank_random(users, n_items=3, k=5, seed=42)
