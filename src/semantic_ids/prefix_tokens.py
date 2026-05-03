"""Hierarchical prefix-token vocabulary."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

OOV_TOKEN = "<UNK_l>"
OOV_INDEX = 0


@dataclasses.dataclass(frozen=True)
class PrefixVocab:
    """Per-level mapping of raw code values to contiguous prefix-token ids."""

    depth: int
    vocabs: tuple[dict[int, int], ...]
    sizes: tuple[int, ...]
    source: str

    def __post_init__(self) -> None:
        assert len(self.vocabs) == self.depth, (
            f"PrefixVocab.depth={self.depth} but len(vocabs)={len(self.vocabs)}"
        )
        assert len(self.sizes) == self.depth
        for l, v in enumerate(self.vocabs):
            assert OOV_INDEX not in v.values(), (
                f"level {l}: dense id {OOV_INDEX} reserved for OOV but seen in vocab"
            )
            seen_ids = set(v.values())
            assert seen_ids == set(range(1, len(v) + 1)), (
                f"level {l}: dense ids must be contiguous starting from 1"
            )
            assert self.sizes[l] == len(v) + 1, (
                f"level {l}: sizes[l]={self.sizes[l]} but vocab+OOV={len(v) + 1}"
            )


def build_prefix_vocab(
    train_codes: np.ndarray,
    *,
    source: str,
) -> PrefixVocab:
    """Build a per-level prefix-token vocabulary from train codes."""
    if train_codes.ndim != 2:
        raise ValueError(f"train_codes must be 2D, got shape {train_codes.shape}")
    n_users, depth = train_codes.shape
    if n_users == 0:
        raise ValueError("train_codes has no rows; cannot build vocabulary")
    if not np.issubdtype(train_codes.dtype, np.integer):
        raise TypeError(f"train_codes must be integer dtype, got {train_codes.dtype}")
    if (train_codes < 0).any():
        raise ValueError("train_codes contains negative values; not supported")

    vocabs: list[dict[int, int]] = []
    sizes: list[int] = []
    for l in range(depth):
        uniques = np.unique(train_codes[:, l]).tolist()
        v = {int(code): i + 1 for i, code in enumerate(uniques)}
        vocabs.append(v)
        sizes.append(len(v) + 1)
    return PrefixVocab(
        depth=depth,
        vocabs=tuple(vocabs),
        sizes=tuple(sizes),
        source=source,
    )


def encode_prefix(
    codes: np.ndarray,
    vocab: PrefixVocab,
) -> tuple[np.ndarray, np.ndarray]:
    """Remap raw codes to dense prefix-token ids using a frozen vocabulary."""
    if codes.ndim != 2:
        raise ValueError(f"codes must be 2D, got shape {codes.shape}")
    if codes.shape[1] != vocab.depth:
        raise ValueError(
            f"codes.shape[1]={codes.shape[1]} but vocab.depth={vocab.depth}"
        )
    if not np.issubdtype(codes.dtype, np.integer):
        raise TypeError(f"codes must be integer dtype, got {codes.dtype}")

    n, depth = codes.shape
    encoded = np.zeros((n, depth), dtype=np.int64)
    oov_mask = np.zeros((n, depth), dtype=bool)
    for l in range(depth):
        v = vocab.vocabs[l]
        col = codes[:, l]
        uniques = np.unique(col)
        out_col = np.zeros(n, dtype=np.int64)
        oov_col = np.zeros(n, dtype=bool)
        for u in uniques:
            mapped = v.get(int(u))
            mask = col == u
            if mapped is None:
                oov_col |= mask
            else:
                out_col[mask] = mapped
        encoded[:, l] = out_col
        oov_mask[:, l] = oov_col
    return encoded, oov_mask


def save_vocab(vocab: PrefixVocab, path: Path | str) -> Path:
    """Serialise vocabulary to a deterministic JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "depth": vocab.depth,
        "source": vocab.source,
        "oov_token": OOV_TOKEN,
        "oov_index": OOV_INDEX,
        "sizes": list(vocab.sizes),
        "vocabs": [
            {str(k): int(v) for k, v in sorted(level.items(), key=lambda kv: kv[0])}
            for level in vocab.vocabs
        ],
    }
    text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def load_vocab(path: Path | str) -> PrefixVocab:
    """Load vocabulary from a JSON file written by :func:`save_vocab`."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1:
        raise ValueError(f"unsupported vocab version: {payload.get('version')}")
    depth = int(payload["depth"])
    sizes = tuple(int(s) for s in payload["sizes"])
    source = str(payload.get("source", ""))
    vocabs = tuple(
        {int(k): int(v) for k, v in level.items()}
        for level in payload["vocabs"]
    )
    return PrefixVocab(depth=depth, vocabs=vocabs, sizes=sizes, source=source)


def sha256_of_vocab(path: Path | str) -> str:
    """Return SHA-256 hex digest of an on-disk vocab JSON file."""
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_codes_no_inplace_mutation(
    codes: np.ndarray, encoded: np.ndarray
) -> None:
    """Soft assertion: ``encoded`` should not share storage with ``codes``."""
    assert encoded.base is not codes, "encode_prefix must allocate fresh array"
    assert encoded is not codes


def aggregate_oov_rates(
    oov_mask: np.ndarray, depth: int
) -> dict[str, float]:
    """Return ``{ 'level_l_oov_rate': float }`` summary of OOV occurrences."""
    out: dict[str, float] = {}
    for l in range(depth):
        out[f"level_{l + 1}_oov_rate"] = float(oov_mask[:, l].mean())
    out["any_level_oov_rate"] = float(oov_mask.any(axis=1).mean())
    return out
