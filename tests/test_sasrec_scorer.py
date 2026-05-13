from __future__ import annotations

from pathlib import Path

import numpy as np

from src.retrieval.sasrec_scorer import (
    load_sasrec_artifacts,
    score_candidates,
    score_full_catalog,
)


def _legacy_rerank(
    candidates: np.ndarray,
    z_users: np.ndarray,
    item_matrix: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Verbatim reproduction of the pre-refactor inline rerank body."""
    n_q, M = candidates.shape
    K = min(top_k, M)
    out_items = np.zeros((n_q, K), dtype=np.int64)
    out_scores = np.zeros((n_q, K), dtype=np.float32)
    batch = 512
    for s in range(0, n_q, batch):
        e = min(s + batch, n_q)
        z_b = z_users[s:e]
        cands_b = candidates[s:e]
        item_emb = item_matrix[cands_b]
        scores = np.einsum("bd,bmd->bm", z_b, item_emb).astype(np.float64)
        primary = np.argsort(cands_b, axis=1, kind="stable")
        ordered_by_id_scores = np.take_along_axis(scores, primary, axis=1)
        ordered_by_id_items = np.take_along_axis(cands_b, primary, axis=1)
        secondary = np.argsort(-ordered_by_id_scores, axis=1, kind="stable")
        sorted_scores = np.take_along_axis(ordered_by_id_scores, secondary, axis=1)
        sorted_items = np.take_along_axis(ordered_by_id_items, secondary, axis=1)
        out_items[s:e] = sorted_items[:, :K].astype(np.int64)
        out_scores[s:e] = sorted_scores[:, :K].astype(np.float32)
    return out_items, out_scores


def test_score_candidates_matches_legacy_inline():
    rng = np.random.default_rng(0)
    n_users, M, n_items, d = 12, 17, 50, 5
    z_users = rng.standard_normal((n_users, d)).astype(np.float32)
    item_matrix = rng.standard_normal((n_items, d)).astype(np.float32)
    candidates = rng.integers(0, n_items, size=(n_users, M)).astype(np.int64)

    items_new, scores_new = score_candidates(candidates, z_users, item_matrix, top_k=10)
    items_legacy, scores_legacy = _legacy_rerank(candidates, z_users, item_matrix, top_k=10)

    np.testing.assert_array_equal(items_new, items_legacy)
    np.testing.assert_array_equal(scores_new, scores_legacy)


def test_score_candidates_tie_break_by_item_id():
    z_users = np.zeros((1, 3), dtype=np.float32)
    item_matrix = np.zeros((10, 3), dtype=np.float32)
    candidates = np.array([[7, 3, 5]], dtype=np.int64)
    items, scores = score_candidates(candidates, z_users, item_matrix, top_k=3)
    np.testing.assert_array_equal(items[0], np.array([3, 5, 7], dtype=np.int64))
    assert np.allclose(scores[0], 0.0)


def test_score_candidates_top_k_clamped_to_M():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((2, 4)).astype(np.float32)
    items_mat = rng.standard_normal((20, 4)).astype(np.float32)
    cands = rng.integers(0, 20, size=(2, 5)).astype(np.int64)
    items, scores = score_candidates(cands, z, items_mat, top_k=100)
    assert items.shape == (2, 5)
    assert scores.shape == (2, 5)


def test_score_full_catalog_matches_argsort_baseline():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((6, 4)).astype(np.float32)
    items_mat = rng.standard_normal((25, 4)).astype(np.float32)
    full_scores = (z @ items_mat.T).astype(np.float64)
    expected_order = np.argsort(-full_scores, axis=1, kind="stable")[:, :5]
    expected_scores = np.take_along_axis(full_scores, expected_order, axis=1).astype(np.float32)

    items, scores = score_full_catalog(z, items_mat, top_k=5, batch_size=3)
    np.testing.assert_array_equal(items, expected_order.astype(np.int64))
    np.testing.assert_allclose(scores, expected_scores, atol=1e-6)


def test_load_sasrec_artifacts_shapes(tmp_path: Path):
    run = tmp_path / "sasrec_test"
    run.mkdir()
    n_users, n_items, d = 7, 13, 4
    np.save(run / "test_vecs.npy", np.zeros((n_users, d), dtype=np.float32))
    np.save(run / "test_user_ids.npy", np.arange(n_users, dtype=np.int64))
    np.save(run / "item_matrix.npy", np.zeros((n_items, d), dtype=np.float32))

    z, items_mat, uids = load_sasrec_artifacts(run, "test")
    assert z.shape == (n_users, d) and z.dtype == np.float32
    assert items_mat.shape == (n_items, d) and items_mat.dtype == np.float32
    assert uids.shape == (n_users,) and uids.dtype == np.int64
