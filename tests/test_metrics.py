from __future__ import annotations

import math

import torch

import pytest

from src.metrics.metrics import (
    Coverage,
    DCG,
    HitRate,
    NDCG,
    Recall,
    calc_metrics,
    create_target_mask,
    cut_off_ranked,
    per_user_primary,
)
from src.metrics.ranking import Ranked, Targets


def _make_case(rank_item_ids: list[list[int]], target_item_ids: list[list[int]], n_items: int):
    user_ids = torch.arange(len(rank_item_ids), dtype=torch.long)
    item_ids_t = torch.tensor(rank_item_ids, dtype=torch.long)
    scores = torch.arange(item_ids_t.shape[1], 0, -1, dtype=torch.float32).expand(item_ids_t.shape).contiguous()
    ranked = Ranked(user_ids=user_ids, item_ids=item_ids_t, scores=scores, num_item_ids=n_items)
    targets = Targets(
        user_ids=user_ids.clone(),
        item_ids=[torch.tensor(x, dtype=torch.long) for x in target_item_ids],
    )
    return ranked, targets


def test_ndcg_ideal_equals_one():
    ranked, targets = _make_case(
        rank_item_ids=[[5, 7, 9, 1, 2, 3, 4, 6, 8, 0]],
        target_item_ids=[[5, 7, 9]],
        n_items=20,
    )
    mask = create_target_mask(ranked, targets, show_progress=False)
    ndcg = NDCG()(ranked, targets, mask, ks=[3, 10])
    assert math.isclose(ndcg[3], 1.0, abs_tol=1e-6), f"NDCG@3 should be 1, got {ndcg[3]}"
    assert math.isclose(ndcg[10], 1.0, abs_tol=1e-6), f"NDCG@10 should be 1, got {ndcg[10]}"


def test_ndcg_less_than_one_for_imperfect():
    ranked, targets = _make_case(
        rank_item_ids=[[5, 7, 9, 1]],
        target_item_ids=[[7]],
        n_items=20,
    )
    mask = create_target_mask(ranked, targets, show_progress=False)
    ndcg = NDCG()(ranked, targets, mask, ks=[2])
    expected = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
    assert math.isclose(ndcg[2], expected, abs_tol=1e-6), f"NDCG@2 expected {expected}, got {ndcg[2]}"


def test_hitrate():
    ranked, targets = _make_case(
        rank_item_ids=[[5, 7, 9, 1], [0, 1, 2, 3]],
        target_item_ids=[[7], [99]],
        n_items=100,
    )
    mask = create_target_mask(ranked, targets, show_progress=False)
    hr = HitRate()(ranked, targets, mask, ks=[2, 4])
    assert math.isclose(hr[2], 0.5, abs_tol=1e-6), f"HitRate@2 expected 0.5, got {hr[2]}"
    assert math.isclose(hr[4], 0.5, abs_tol=1e-6), f"HitRate@4 expected 0.5, got {hr[4]}"


def test_recall_capping():
    ranked_items = [
        [0, 1, 2, 3, 4, 20, 21, 22, 23, 24],
        [100, 101, 102, 50, 51, 52, 53, 54, 99, 98],
    ]
    targets_list = [
        list(range(5)),
        list(range(20)),
    ]
    ranked, targets = _make_case(
        rank_item_ids=ranked_items,
        target_item_ids=targets_list,
        n_items=200,
    )
    mask = create_target_mask(ranked, targets, show_progress=False)
    recall = Recall()(ranked, targets, mask, ks=[10])
    assert math.isclose(recall[10], 0.5, abs_tol=1e-6), f"Recall@10 expected 0.5, got {recall[10]}"


def test_coverage():
    ranked, targets = _make_case(
        rank_item_ids=[[0, 1, 2, 3], [0, 1, 4, 5]],
        target_item_ids=[[0], [0]],
        n_items=100,
    )
    cov = Coverage()(ranked, targets, None, ks=[3])
    assert math.isclose(cov[3], 0.04, abs_tol=1e-6), f"Coverage@3 expected 0.04, got {cov[3]}"


def test_dcg():
    ranked, targets = _make_case(
        rank_item_ids=[[5, 7, 9, 1]],
        target_item_ids=[[5, 9]],
        n_items=20,
    )
    mask = create_target_mask(ranked, targets, show_progress=False)
    dcg = DCG()(ranked, targets, mask, ks=[3])
    assert math.isclose(dcg[3], 1.5, abs_tol=1e-6), f"DCG@3 expected 1.5, got {dcg[3]}"


def test_calc_metrics_end_to_end():
    ranked, targets = _make_case(
        rank_item_ids=[[5, 7, 9, 1, 2]],
        target_item_ids=[[5, 7]],
        n_items=20,
    )
    out = calc_metrics(
        ranked, targets,
        ["recall@5", "ndcg@5", "hitrate@5", "coverage@5"],
        show_progress=False,
    )
    assert "recall" in out and 5 in out["recall"]
    assert math.isclose(out["hitrate"][5], 1.0, abs_tol=1e-6)


def test_per_user_primary_shapes():
    ranked, targets = _make_case(
        rank_item_ids=[[5, 7, 9, 1], [0, 1, 2, 3]],
        target_item_ids=[[7], [99]],
        n_items=100,
    )
    pu = per_user_primary(ranked, targets, k=2)
    assert pu["user_ids"].shape == (2,)
    assert pu["recall"].shape == (2,)
    assert pu["ndcg"].shape == (2,)
    assert math.isclose(pu["recall"][0].item(), 1.0, abs_tol=1e-6)
    assert math.isclose(pu["recall"][1].item(), 0.0, abs_tol=1e-6)


def test_target_dedup():
    user_ids = torch.tensor([0], dtype=torch.long)
    targets = Targets(
        user_ids=user_ids,
        item_ids=[torch.tensor([5, 5, 7, 7, 9], dtype=torch.long)],
    )
    assert targets.lengths.tolist() == [3], f"expected dedup to 3, got {targets.lengths.tolist()}"




def test_cut_off_ranked_preserves_target_order_when_ranked_is_shuffled():
    """P3: ranked with users [3,1,2] and targets [1,2,3] must produce rows"""
    ranked_uids = torch.tensor([3, 1, 2], dtype=torch.long)
    items = torch.tensor([[30, 31], [10, 11], [20, 21]], dtype=torch.long)
    scores = torch.tensor([[0.9, 0.8], [0.7, 0.6], [0.5, 0.4]], dtype=torch.float32)
    ranked = Ranked(user_ids=ranked_uids, item_ids=items, scores=scores, num_item_ids=100)

    target_uids = torch.tensor([1, 2, 3], dtype=torch.long)
    targets = Targets(
        user_ids=target_uids,
        item_ids=[
            torch.tensor([10], dtype=torch.long),
            torch.tensor([20], dtype=torch.long),
            torch.tensor([30], dtype=torch.long),
        ],
    )

    trimmed = cut_off_ranked(ranked, targets)
    assert trimmed.user_ids.tolist() == [1, 2, 3]
    assert trimmed.item_ids.tolist() == [[10, 11], [20, 21], [30, 31]]
    assert torch.allclose(trimmed.scores, torch.tensor(
        [[0.7, 0.6], [0.5, 0.4], [0.9, 0.8]], dtype=torch.float32
    ))


def test_cut_off_ranked_fast_path_when_already_aligned():
    """If ranked.user_ids already match targets order, no reorder needed."""
    uids = torch.tensor([1, 2, 3], dtype=torch.long)
    items = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.long)
    scores = torch.tensor([[0.9, 0.8], [0.7, 0.6], [0.5, 0.4]], dtype=torch.float32)
    ranked = Ranked(user_ids=uids, item_ids=items, scores=scores, num_item_ids=100)
    targets = Targets(
        user_ids=uids.clone(),
        item_ids=[torch.tensor([10], dtype=torch.long),
                  torch.tensor([20], dtype=torch.long),
                  torch.tensor([30], dtype=torch.long)],
    )
    trimmed = cut_off_ranked(ranked, targets)
    assert torch.equal(trimmed.user_ids, uids)
    assert torch.equal(trimmed.item_ids, items)


def test_cut_off_ranked_raises_when_targets_missing_from_ranked():
    """If target uids are not a subset of ranked uids, must fail loudly."""
    ranked_uids = torch.tensor([1, 2], dtype=torch.long)
    items = torch.tensor([[10, 11], [20, 21]], dtype=torch.long)
    scores = torch.tensor([[0.9, 0.8], [0.7, 0.6]], dtype=torch.float32)
    ranked = Ranked(user_ids=ranked_uids, item_ids=items, scores=scores, num_item_ids=100)
    target_uids = torch.tensor([1, 2, 3], dtype=torch.long)
    targets = Targets(
        user_ids=target_uids,
        item_ids=[torch.tensor([10], dtype=torch.long),
                  torch.tensor([20], dtype=torch.long),
                  torch.tensor([30], dtype=torch.long)],
    )
    with pytest.raises(AssertionError):
        cut_off_ranked(ranked, targets)


def test_per_user_primary_alignment_under_shuffled_ranked():
    """Integration: per_user_primary must be correct even when ranked is shuffled."""
    ranked_uids = torch.tensor([3, 1, 2], dtype=torch.long)
    items = torch.tensor([[99, 99], [10, 99], [99, 20]], dtype=torch.long)
    scores = torch.tensor([[0.9, 0.8], [0.7, 0.6], [0.5, 0.4]], dtype=torch.float32)
    ranked = Ranked(user_ids=ranked_uids, item_ids=items, scores=scores, num_item_ids=100)

    target_uids = torch.tensor([1, 2, 3], dtype=torch.long)
    targets = Targets(
        user_ids=target_uids,
        item_ids=[torch.tensor([10], dtype=torch.long),
                  torch.tensor([20], dtype=torch.long),
                  torch.tensor([30], dtype=torch.long)],
    )

    pu = per_user_primary(ranked, targets, k=2, show_progress=False)
    assert pu["user_ids"].tolist() == [1, 2, 3]
    assert pu["recall"].tolist() == [1.0, 1.0, 0.0]
