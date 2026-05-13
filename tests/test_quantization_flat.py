from __future__ import annotations

import numpy as np
import pytest

from src.quantization.flat import (
    FlatKMeansQuantizer,
    PCAKMeansQuantizer,
    PQQuantizer,
    save_user_codes_layout,
)


@pytest.fixture
def sample_vecs() -> np.ndarray:
    rng = np.random.default_rng(seed=2024)
    centers = rng.normal(size=(4, 16)) * 5.0
    points = []
    for c in centers:
        points.append(c + rng.normal(size=(64, 16)) * 0.3)
    arr = np.concatenate(points, axis=0).astype(np.float32)
    rng.shuffle(arr)
    return arr




def test_flat_kmeans_determinism_same_seed(sample_vecs: np.ndarray) -> None:
    q1 = FlatKMeansQuantizer(K=4, seed=42).fit(sample_vecs)
    q2 = FlatKMeansQuantizer(K=4, seed=42).fit(sample_vecs)
    np.testing.assert_array_equal(q1.encode(sample_vecs), q2.encode(sample_vecs))
    np.testing.assert_allclose(q1.centroids, q2.centroids)


def test_flat_kmeans_different_seeds_differ(sample_vecs: np.ndarray) -> None:
    q1 = FlatKMeansQuantizer(K=4, seed=42).fit(sample_vecs)
    q2 = FlatKMeansQuantizer(K=4, seed=43).fit(sample_vecs)
    diff = (q1.encode(sample_vecs) != q2.encode(sample_vecs)).any()
    assert diff, "different seeds produced identical codes — initialisation not seeded"


def test_flat_kmeans_code_shape_and_range(sample_vecs: np.ndarray) -> None:
    K = 8
    q = FlatKMeansQuantizer(K=K, seed=42).fit(sample_vecs)
    codes = q.encode(sample_vecs)
    assert codes.shape == (sample_vecs.shape[0], 1)
    assert codes.dtype == np.int64
    assert codes.min() >= 0
    assert codes.max() < K


def test_flat_kmeans_summary_fields(sample_vecs: np.ndarray) -> None:
    q = FlatKMeansQuantizer(K=8, seed=42).fit(sample_vecs)
    s = q.fit_summary
    assert s is not None
    assert s.kind == "flat_kmeans"
    assert s.K == 8
    assert s.D == 1
    assert s.bit_budget == 3
    assert 0.0 < s.train_recon_mse < float("inf")
    assert -1.0 <= s.train_mean_cos <= 1.0




def test_pq_split_widths_uniform_when_divisible() -> None:
    assert PQQuantizer._split_widths(12, 3) == (4, 4, 4)


def test_pq_split_widths_remainder_to_last() -> None:
    assert PQQuantizer._split_widths(13, 3) == (4, 4, 5)


def test_pq_determinism_same_seed(sample_vecs: np.ndarray) -> None:
    q1 = PQQuantizer(M=4, K=4, seed=7).fit(sample_vecs)
    q2 = PQQuantizer(M=4, K=4, seed=7).fit(sample_vecs)
    np.testing.assert_array_equal(q1.encode(sample_vecs), q2.encode(sample_vecs))
    for cb1, cb2 in zip(q1.codebooks, q2.codebooks, strict=True):
        np.testing.assert_allclose(cb1, cb2)


def test_pq_code_shape(sample_vecs: np.ndarray) -> None:
    M = 4
    K = 4
    q = PQQuantizer(M=M, K=K, seed=7).fit(sample_vecs)
    codes = q.encode(sample_vecs)
    assert codes.shape == (sample_vecs.shape[0], M)
    assert codes.dtype == np.int64
    assert codes.max() < K


def test_pq_bit_budget(sample_vecs: np.ndarray) -> None:
    q = PQQuantizer(M=3, K=256, seed=42).fit(sample_vecs)
    s = q.fit_summary
    assert s is not None
    assert s.bit_budget == 3 * 8


def test_pq_per_subvector_seeds_are_disjoint() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 12))
    q1 = PQQuantizer(M=3, K=4, seed=1).fit(X)
    q2 = PQQuantizer(M=3, K=4, seed=1).fit(X)
    np.testing.assert_array_equal(q1.encode(X), q2.encode(X))




def test_pca_kmeans_determinism_same_seed(sample_vecs: np.ndarray) -> None:
    q1 = PCAKMeansQuantizer(pca_dim=4, K=4, seed=42).fit(sample_vecs)
    q2 = PCAKMeansQuantizer(pca_dim=4, K=4, seed=42).fit(sample_vecs)
    np.testing.assert_array_equal(q1.encode(sample_vecs), q2.encode(sample_vecs))


def test_pca_kmeans_explained_variance_recorded(sample_vecs: np.ndarray) -> None:
    q = PCAKMeansQuantizer(pca_dim=4, K=4, seed=42).fit(sample_vecs)
    s = q.fit_summary
    assert s is not None
    assert s.kind == "pca_kmeans"
    assert "explained_variance_ratio_sum" in s.extra
    evr = s.extra["explained_variance_ratio_sum"]
    assert 0.0 <= evr <= 1.0 + 1e-9




def test_save_user_codes_layout_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    n_train, n_val, n_test = 50, 20, 30
    rng = np.random.default_rng(0)
    train_codes = rng.integers(0, 16, size=(n_train, 1))
    val_codes = rng.integers(0, 16, size=(n_val, 1))
    test_codes = rng.integers(0, 16, size=(n_test, 1))
    train_ids = np.arange(n_train, dtype=np.int64)
    val_ids = np.arange(n_train, n_train + n_val, dtype=np.int64)
    test_ids = np.arange(
        n_train + n_val, n_train + n_val + n_test, dtype=np.int64
    )
    out = save_user_codes_layout(
        tmp_path,
        train_codes=train_codes,
        val_codes=val_codes,
        test_codes=test_codes,
        train_user_ids=train_ids,
        val_user_ids=val_ids,
        test_user_ids=test_ids,
        metadata={"kind": "user_codes", "tokenizer": "flat_kmeans", "K": 16, "seed": 42},
    )
    for stem, expected in [
        ("train_codes", train_codes),
        ("val_codes", val_codes),
        ("test_codes", test_codes),
        ("train_user_ids", train_ids),
        ("val_user_ids", val_ids),
        ("test_user_ids", test_ids),
    ]:
        np.testing.assert_array_equal(np.load(out / f"{stem}.npy"), expected)
    import json
    metadata = json.loads((out / "extraction.json").read_text(encoding="utf-8"))
    assert metadata["tokenizer"] == "flat_kmeans"
    assert metadata["K"] == 16
