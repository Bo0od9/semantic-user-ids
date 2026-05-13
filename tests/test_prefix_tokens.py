from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.semantic_ids import prefix_tokens as pt
from src.semantic_ids.prefix_tokens import (
    OOV_INDEX,
    PrefixVocab,
    aggregate_oov_rates,
    build_prefix_vocab,
    encode_prefix,
    load_vocab,
    save_vocab,
    sha256_of_vocab,
)


def _toy_codes() -> np.ndarray:
    """Toy 6-user × 3-level code matrix with overlapping prefixes."""
    return np.array(
        [
            [0, 5, 12],
            [0, 5, 11],
            [1, 7, 30],
            [1, 7, 30],
            [2, 9, 50],
            [2, 9, 51],
        ],
        dtype=np.int64,
    )




def test_build_vocab_basic_shape_and_oov_reservation() -> None:
    codes = _toy_codes()
    vocab = build_prefix_vocab(codes, source="toy_train")
    assert vocab.depth == 3
    assert len(vocab.vocabs) == 3
    assert vocab.sizes == (4, 4, 6)
    for level_vocab in vocab.vocabs:
        assert OOV_INDEX not in level_vocab.values()
        assert min(level_vocab.values()) == 1


def test_build_vocab_dense_contiguous_ids() -> None:
    codes = _toy_codes()
    vocab = build_prefix_vocab(codes, source="toy")
    for l, v in enumerate(vocab.vocabs):
        ids = sorted(v.values())
        assert ids == list(range(1, len(v) + 1)), (
            f"level {l} dense ids must be contiguous starting from 1, got {ids}"
        )


def test_build_vocab_deterministic_sorted_keys() -> None:
    """Vocab id order should be deterministic (sorted by raw code value)."""
    codes = np.array([[3, 0], [1, 0], [2, 0], [3, 0]], dtype=np.int64)
    vocab = build_prefix_vocab(codes, source="t")
    assert vocab.vocabs[0] == {1: 1, 2: 2, 3: 3}


def test_build_vocab_rejects_invalid_dtype() -> None:
    codes = np.array([[0.0, 1.0]], dtype=np.float32)
    with pytest.raises(TypeError):
        build_prefix_vocab(codes, source="t")


def test_build_vocab_rejects_negative_codes() -> None:
    codes = np.array([[-1, 0], [0, 1]], dtype=np.int64)
    with pytest.raises(ValueError):
        build_prefix_vocab(codes, source="t")


def test_build_vocab_rejects_1d() -> None:
    with pytest.raises(ValueError):
        build_prefix_vocab(np.array([0, 1, 2], dtype=np.int64), source="t")


def test_build_vocab_rejects_empty() -> None:
    with pytest.raises(ValueError):
        build_prefix_vocab(np.zeros((0, 3), dtype=np.int64), source="t")




def test_encode_round_trip_train() -> None:
    """Encoding train codes back gives non-OOV dense ids matching vocab."""
    codes = _toy_codes()
    vocab = build_prefix_vocab(codes, source="t")
    encoded, oov = encode_prefix(codes, vocab)
    assert encoded.shape == codes.shape
    assert not oov.any()
    assert (encoded > 0).all()
    for l in range(vocab.depth):
        inv = {dense: raw for raw, dense in vocab.vocabs[l].items()}
        for i in range(codes.shape[0]):
            assert inv[encoded[i, l]] == codes[i, l]


def test_encode_oov_falls_back_to_zero() -> None:
    """Codes not seen on train get OOV_INDEX = 0."""
    train = _toy_codes()
    test = np.array(
        [
            [0, 5, 12],
            [1, 8, 30],
            [2, 9, 99],
            [10, 5, 12],
        ],
        dtype=np.int64,
    )
    vocab = build_prefix_vocab(train, source="t")
    encoded, oov = encode_prefix(test, vocab)
    assert oov[0].tolist() == [False, False, False]
    assert (encoded[0] > 0).all()
    assert oov[1].tolist() == [False, True, False]
    assert encoded[1, 1] == OOV_INDEX
    assert oov[2].tolist() == [False, False, True]
    assert encoded[2, 2] == OOV_INDEX
    assert oov[3].tolist() == [True, False, False]
    assert encoded[3, 0] == OOV_INDEX


def test_encode_rejects_shape_mismatch() -> None:
    train = _toy_codes()
    vocab = build_prefix_vocab(train, source="t")
    bad = np.zeros((4, 5), dtype=np.int64)
    with pytest.raises(ValueError):
        encode_prefix(bad, vocab)


def test_encode_rejects_non_integer_dtype() -> None:
    train = _toy_codes()
    vocab = build_prefix_vocab(train, source="t")
    bad = train.astype(np.float64)
    with pytest.raises(TypeError):
        encode_prefix(bad, vocab)




def test_save_load_round_trip(tmp_path: Path) -> None:
    codes = _toy_codes()
    vocab = build_prefix_vocab(codes, source="train_codes_seed42")
    out = save_vocab(vocab, tmp_path / "vocab.json")
    assert out.exists()
    loaded = load_vocab(out)
    assert loaded.depth == vocab.depth
    assert loaded.sizes == vocab.sizes
    assert loaded.source == vocab.source
    for l in range(vocab.depth):
        assert loaded.vocabs[l] == vocab.vocabs[l]


def test_save_is_byte_stable_for_sha(tmp_path: Path) -> None:
    """Saving the same vocab twice (in the same process) yields identical SHA-256."""
    codes = _toy_codes()
    v = build_prefix_vocab(codes, source="t")
    p1 = save_vocab(v, tmp_path / "a.json")
    p2 = save_vocab(v, tmp_path / "b.json")
    assert sha256_of_vocab(p1) == sha256_of_vocab(p2)
    assert p1.read_bytes() == p2.read_bytes()


def test_save_json_keys_sorted_per_level(tmp_path: Path) -> None:
    """JSON file lists per-level dict keys in ascending raw-code order."""
    codes = np.array([[3, 9], [1, 5], [2, 7]], dtype=np.int64)
    v = build_prefix_vocab(codes, source="t")
    p = save_vocab(v, tmp_path / "v.json")
    payload = json.loads(p.read_text(encoding="utf-8"))
    keys_l1 = list(payload["vocabs"][0].keys())
    assert keys_l1 == ["1", "2", "3"]


def test_post_init_rejects_corrupted_vocab() -> None:
    """Manually-constructed PrefixVocab with non-contiguous ids must fail."""
    with pytest.raises(AssertionError):
        PrefixVocab(
            depth=1,
            vocabs=({5: 1, 7: 3},),
            sizes=(3,),
            source="t",
        )


def test_post_init_rejects_oov_index_in_values() -> None:
    with pytest.raises(AssertionError):
        PrefixVocab(
            depth=1,
            vocabs=({5: 0},),
            sizes=(2,),
            source="t",
        )




def test_aggregate_oov_rates_zero_for_train() -> None:
    codes = _toy_codes()
    v = build_prefix_vocab(codes, source="t")
    _, oov = encode_prefix(codes, v)
    rates = aggregate_oov_rates(oov, depth=v.depth)
    for l in range(v.depth):
        assert rates[f"level_{l + 1}_oov_rate"] == 0.0
    assert rates["any_level_oov_rate"] == 0.0


def test_aggregate_oov_rates_picks_up_unseen() -> None:
    train = _toy_codes()
    test = np.array([[0, 5, 12], [99, 5, 12]], dtype=np.int64)
    v = build_prefix_vocab(train, source="t")
    _, oov = encode_prefix(test, v)
    rates = aggregate_oov_rates(oov, depth=v.depth)
    assert rates["level_1_oov_rate"] == 0.5
    assert rates["level_2_oov_rate"] == 0.0
    assert rates["any_level_oov_rate"] == 0.5
