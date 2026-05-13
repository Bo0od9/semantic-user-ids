from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.semantic_stats.segments import (
    assign_segment,
    freeze_quartile_edges,
    history_length,
    mainstreamness,
    repeatness,
    semantic_stability_lvl1,
    tailness,
    taste_entropy,
)


def _toy_train(n_users: int = 5, base: int = 0) -> pl.DataFrame:
    """Tiny train table with 5 users × variable history lengths."""
    rows: list[dict] = []
    for uid in range(n_users):
        n = 2 * uid + 1
        for k in range(n):
            rows.append(
                {
                    "uid": np.uint32(uid + base),
                    "timestamp": np.uint32(k),
                    "item_id": np.uint32((uid * 7 + k) % 11),
                    "is_organic": np.uint8(1),
                    "played_ratio_pct": np.uint16(80),
                    "track_length_seconds": np.uint32(180),
                }
            )
    return pl.DataFrame(rows)


def test_no_test_leak_in_mainstreamness():
    """Mutating items that exist only in test data does NOT change mainstreamness."""
    train = _toy_train()
    pop = pd.Series([3, 5, 1, 100, 2, 4, 6, 7, 8, 9, 10], name="distinct_pop")
    pop.index.name = "item_id"

    out1 = mainstreamness(train, distinct_pop=pop)

    pop_with_test = pop.copy()
    pop_with_test.loc[999] = 1_000_000
    out2 = mainstreamness(train, distinct_pop=pop_with_test)

    pd.testing.assert_series_equal(out1, out2)


def test_history_length_matches_train_groupby():
    """history_length(train) equals train.groupby('uid').size()."""
    train = _toy_train()
    out = history_length(train)
    expected = train.group_by("uid").len().rename({"len": "history_length"}).sort("uid")
    expected_s = pd.Series(
        expected["history_length"].to_numpy(),
        index=expected["uid"].to_numpy(),
        name="history_length",
    )
    expected_s.index.name = "uid"
    expected_s = expected_s.sort_index()
    out.index = out.index.astype(expected_s.index.dtype)
    pd.testing.assert_series_equal(out, expected_s)


def test_quartile_edges_deterministic():
    """Two calls with identical input yield identical edges and group sizes."""
    rng = np.random.default_rng(0)
    vals = pd.Series(rng.normal(size=1000), name="x")
    e1 = freeze_quartile_edges(vals, name="x")
    e2 = freeze_quartile_edges(vals, name="x")
    assert e1.q25 == e2.q25
    assert e1.q75 == e2.q75
    assert e1.sizes_train == e2.sizes_train
    assert e1.labels == e2.labels == ("low", "mid", "high")


def test_taste_entropy_zero_for_single_cluster():
    """A user whose distinct history lives entirely in a single level-1 code"""
    train = pl.DataFrame(
        [
            {
                "uid": np.uint32(42),
                "timestamp": np.uint32(t),
                "item_id": np.uint32(it),
                "is_organic": np.uint8(1),
                "played_ratio_pct": np.uint16(80),
                "track_length_seconds": np.uint32(180),
            }
            for t, it in enumerate([1, 2, 3, 1, 2])
        ]
        + [
            {
                "uid": np.uint32(43),
                "timestamp": np.uint32(t),
                "item_id": np.uint32(it),
                "is_organic": np.uint8(1),
                "played_ratio_pct": np.uint16(80),
                "track_length_seconds": np.uint32(180),
            }
            for t, it in enumerate([4, 5])
        ]
    )
    codes_lvl1 = pd.Series(
        {1: 7, 2: 7, 3: 7, 4: 7, 5: 9}, name="code_lvl1"
    )
    out = taste_entropy(train, codes_lvl1)
    assert out.loc[42] == pytest.approx(0.0, abs=1e-10)
    assert out.loc[43] == pytest.approx(1.0, rel=1e-6)


def test_segment_assignment_total_population():
    """Sum of group sizes equals total population, no NaN."""
    rng = np.random.default_rng(1)
    vals = pd.Series(rng.uniform(size=500), name="x", index=np.arange(500))
    edges = freeze_quartile_edges(vals, name="x")
    seg = assign_segment(vals, edges=(edges.q25, edges.q75), labels=edges.labels)
    counts = seg.value_counts().to_dict()
    assert sum(counts.values()) == 500
    assert seg.isna().sum() == 0
    assert set(counts.keys()) == set(edges.labels)


def test_semantic_stability_no_test_label_leak():
    """Function rejects degenerate (collapsed) tokenizer codes; otherwise"""
    train_codes = np.array([[0, 1, 2], [1, 0, 0], [2, 1, 1], [0, 0, 0]], dtype=np.int64)
    test_codes = np.array([[0, 1, 1], [1, 0, 0], [3, 1, 1], [0, 1, 0]], dtype=np.int64)
    uids = np.array([10, 20, 30, 40], dtype=np.int64)
    out = semantic_stability_lvl1(train_codes, test_codes, uids, uids)
    assert out.loc[10]
    assert out.loc[20]
    assert not out.loc[30]
    assert out.loc[40]

    collapsed = np.zeros((4, 3), dtype=np.int64)
    with pytest.raises(ValueError, match="tokenizer collapsed"):
        semantic_stability_lvl1(collapsed, test_codes, uids, uids)


def test_semantic_stability_idempotent():
    """Passing identical train_codes for both halves yields all-True."""
    codes = np.array([[0, 1, 2], [1, 0, 0], [2, 1, 1], [3, 0, 0]], dtype=np.int64)
    uids = np.array([10, 20, 30, 40], dtype=np.int64)
    out = semantic_stability_lvl1(codes, codes.copy(), uids, uids)
    assert out.all()



def test_repeatness_full_repeats():
    """User who listens to the same item N times → repeatness = 1 - 1/N."""
    train = pl.DataFrame(
        [
            {
                "uid": np.uint32(7),
                "timestamp": np.uint32(t),
                "item_id": np.uint32(99),
                "is_organic": np.uint8(1),
                "played_ratio_pct": np.uint16(80),
                "track_length_seconds": np.uint32(180),
            }
            for t in range(5)
        ]
    )
    out = repeatness(train)
    assert out.loc[7] == pytest.approx(0.8, abs=1e-9)


def test_tailness_zero_when_no_tail_items():
    """User with no tail items in history → tailness = 0."""
    train = _toy_train()
    is_tail = pd.Series({i: False for i in range(15)}, name="is_tail")
    is_tail.index.name = "item_id"
    out = tailness(train, is_tail)
    assert (out == 0.0).all()
