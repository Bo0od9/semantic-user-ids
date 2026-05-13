from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.catboost_ranker.sasrec_scores import SasrecScoreProvider
from src.data import ItemIdMap


@pytest.fixture
def fake_artifacts(tmp_path: Path) -> tuple[Path, ItemIdMap, np.ndarray]:
    """Build a synthetic ``artifacts/user_vectors/<run>`` directory."""
    base = tmp_path / "user_vectors" / "fake_run"
    base.mkdir(parents=True, exist_ok=True)

    all_uids = np.array([10, 20, 30, 40, 50], dtype=np.int64)

    train_uids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    train_vecs = np.array(
        [
            [1.0, 0.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [1.0, 3.0],
            [1.0, 4.0],
        ],
        dtype=np.float32,
    )

    val_uids = np.array([10, 20, 30], dtype=np.int64)
    val_vecs = np.array(
        [
            [2.0, 0.0],
            [2.0, 1.0],
            [2.0, 2.0],
        ],
        dtype=np.float32,
    )

    test_uids = np.array([10, 20], dtype=np.int64)
    test_vecs = np.array(
        [
            [3.0, 0.0],
            [3.0, 1.0],
        ],
        dtype=np.float32,
    )

    np.save(base / "train_user_ids.npy", train_uids)
    np.save(base / "train_vecs.npy", train_vecs)
    np.save(base / "val_user_ids.npy", val_uids)
    np.save(base / "val_vecs.npy", val_vecs)
    np.save(base / "test_user_ids.npy", test_uids)
    np.save(base / "test_vecs.npy", test_vecs)

    item_matrix = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )
    np.save(base / "item_matrix.npy", item_matrix)

    item_map = ItemIdMap(dense_to_raw=np.array([100, 200, 300], dtype=np.int64))
    return tmp_path / "user_vectors", item_map, all_uids


def _make_provider(
    fake_artifacts: tuple[Path, ItemIdMap, np.ndarray],
    *,
    permute_seed: int | None = None,
) -> tuple[SasrecScoreProvider, np.ndarray]:
    base_dir, item_map, all_uids = fake_artifacts
    provider = SasrecScoreProvider(
        run_name="fake_run",
        all_uids=all_uids,
        item_id_map=item_map,
        permute_seed=permute_seed,
        base_dir=base_dir,
    )
    return provider, all_uids


def test_score_train_returns_train_state(fake_artifacts):
    """Train-row scoring must use train_vec, NOT test_vec."""
    provider, _ = _make_provider(fake_artifacts)
    score = provider.score("train", np.array([0]), np.array([0]))
    np.testing.assert_allclose(score, [1.0], rtol=1e-6)


def test_score_test_uses_test_state(fake_artifacts):
    """Sanity: test split picks test_vec."""
    provider, _ = _make_provider(fake_artifacts)
    score = provider.score("test", np.array([0]), np.array([0]))
    np.testing.assert_allclose(score, [3.0], rtol=1e-6)


def test_score_val_uses_val_state(fake_artifacts):
    """Sanity: val split picks val_vec."""
    provider, _ = _make_provider(fake_artifacts)
    score = provider.score("val", np.array([2]), np.array([0]))
    np.testing.assert_allclose(score, [2.0], rtol=1e-6)


def test_missing_uid_in_split_raises(fake_artifacts):
    """Fail-fast: uid=40 missing from val, uid=30/40/50 missing from test."""
    provider, _ = _make_provider(fake_artifacts)
    with pytest.raises(RuntimeError, match=r"split='val'.*absent"):
        provider.score("val", np.array([3]), np.array([0]))
    with pytest.raises(RuntimeError, match=r"split='test'.*absent"):
        provider.score("test", np.array([2]), np.array([0]))


def test_invalid_split_raises(fake_artifacts):
    provider, _ = _make_provider(fake_artifacts)
    with pytest.raises(ValueError, match="split must be one of"):
        provider.score("trian", np.array([0]), np.array([0]))


def test_score_full_catalog_shape_and_values(fake_artifacts):
    """score_full_catalog returns (B, n_items) and matches the dot product."""
    provider, _ = _make_provider(fake_artifacts)
    scores = provider.score_full_catalog("test", np.array([0, 1]))
    assert scores.shape == (2, 3)
    np.testing.assert_allclose(scores[0], [3.0, 0.0, 3.0], rtol=1e-6)
    np.testing.assert_allclose(scores[1], [3.0, 1.0, 4.0], rtol=1e-6)


def test_score_full_catalog_missing_uid_raises(fake_artifacts):
    provider, _ = _make_provider(fake_artifacts)
    with pytest.raises(RuntimeError, match=r"split='test'.*absent"):
        provider.score_full_catalog("test", np.array([4]))


def test_legacy_first_wins_documented(fake_artifacts):
    """Reproduce what the legacy _load_user_vec_artifact would return."""
    base_dir, _item_map, _all_uids = fake_artifacts
    base = base_dir / "fake_run"

    splits = ("test", "val", "train")
    vec_by_uid: dict[int, np.ndarray] = {}
    for split in splits:
        uids = np.load(base / f"{split}_user_ids.npy")
        vecs = np.load(base / f"{split}_vecs.npy")
        for uid, vec in zip(uids.tolist(), vecs):
            if int(uid) not in vec_by_uid:
                vec_by_uid[int(uid)] = vec

    np.testing.assert_allclose(vec_by_uid[10], [3.0, 0.0])
    np.testing.assert_allclose(vec_by_uid[30], [2.0, 2.0])
    np.testing.assert_allclose(vec_by_uid[50], [1.0, 4.0])


def test_item_matrix_shape_mismatch_raises(tmp_path: Path):
    base = tmp_path / "user_vectors" / "bad_run"
    base.mkdir(parents=True, exist_ok=True)
    np.save(base / "item_matrix.npy", np.zeros((2, 4), dtype=np.float32))
    for split in ("train", "val", "test"):
        np.save(base / f"{split}_user_ids.npy", np.array([10], dtype=np.int64))
        np.save(base / f"{split}_vecs.npy", np.zeros((1, 4), dtype=np.float32))

    item_map = ItemIdMap(dense_to_raw=np.array([100, 200, 300], dtype=np.int64))
    with pytest.raises(RuntimeError, match="item_matrix has 2 rows"):
        SasrecScoreProvider(
            run_name="bad_run",
            all_uids=np.array([10], dtype=np.int64),
            item_id_map=item_map,
            base_dir=tmp_path / "user_vectors",
        )


def test_d_model_mismatch_raises(tmp_path: Path):
    base = tmp_path / "user_vectors" / "bad_d"
    base.mkdir(parents=True, exist_ok=True)
    np.save(base / "item_matrix.npy", np.zeros((3, 4), dtype=np.float32))
    np.save(base / "train_user_ids.npy", np.array([10], dtype=np.int64))
    np.save(base / "train_vecs.npy", np.zeros((1, 5), dtype=np.float32))
    np.save(base / "val_user_ids.npy", np.array([10], dtype=np.int64))
    np.save(base / "val_vecs.npy", np.zeros((1, 4), dtype=np.float32))
    np.save(base / "test_user_ids.npy", np.array([10], dtype=np.int64))
    np.save(base / "test_vecs.npy", np.zeros((1, 4), dtype=np.float32))

    item_map = ItemIdMap(dense_to_raw=np.array([100, 200, 300], dtype=np.int64))
    with pytest.raises(RuntimeError, match="train_vecs d=5"):
        SasrecScoreProvider(
            run_name="bad_d",
            all_uids=np.array([10], dtype=np.int64),
            item_id_map=item_map,
            base_dir=tmp_path / "user_vectors",
        )
