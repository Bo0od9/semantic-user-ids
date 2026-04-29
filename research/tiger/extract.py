"""Extract user codes from the TIGER-style RQ-VAE."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .tiger_rqvae import TigerRQVAE


@dataclass
class ExtractedCodes:
    codes: np.ndarray
    ids: np.ndarray
    n_collisions: int
    max_dedup_used: int
    n_unique_full_codes: int
    has_dedup_token: bool


@torch.no_grad()
def extract_codes_for_users(
    model: TigerRQVAE,
    vecs: np.ndarray,
    batch_size: int,
    device: torch.device | str,
) -> np.ndarray:
    """Run the model on ``vecs`` -> ``(n, D)`` int64 codes (no dedup)."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    was_training = model.training
    model.eval()
    try:
        n = vecs.shape[0]
        chunks: list[np.ndarray] = []
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            x = torch.from_numpy(vecs[s:e]).to(dev)
            out = model(x, gumbel_t=1.0)
            chunks.append(out.codes.cpu().numpy().astype(np.int64))
        return np.concatenate(chunks, axis=0)
    finally:
        model.train(was_training)


def append_dedup_token(
    codes: np.ndarray,
    ids: np.ndarray,
    max_dedup: int = 1024,
) -> ExtractedCodes:
    """Append a ``c_D`` column for full-code deduplication (TIGER recipe)."""
    assert codes.ndim == 2, f"codes ожидался 2D, получено {codes.shape}"
    assert codes.shape[0] == ids.shape[0], "codes / ids длины не совпадают"

    n, D = codes.shape
    order = np.argsort(ids, kind="stable")
    counts: dict[bytes, int] = defaultdict(int)
    dedup_col = np.zeros(n, dtype=np.int64)
    n_collisions = 0
    max_used = 0
    for idx in order:
        key = codes[idx].tobytes()
        slot = counts[key]
        if slot > 0:
            n_collisions += 1
        if slot >= max_dedup:
            raise RuntimeError(
                f"коллизий больше, чем max_dedup={max_dedup} для prefix={codes[idx].tolist()}; "
                f"увеличьте K/D или max_dedup"
            )
        dedup_col[idx] = slot
        counts[key] = slot + 1
        if slot > max_used:
            max_used = slot

    codes_full = np.concatenate([codes, dedup_col[:, None]], axis=1)
    return ExtractedCodes(
        codes=codes_full,
        ids=ids,
        n_collisions=n_collisions,
        max_dedup_used=max_used,
        n_unique_full_codes=len(counts),
        has_dedup_token=True,
    )


def package_codes_no_dedup(codes: np.ndarray, ids: np.ndarray) -> ExtractedCodes:
    """Wrapper without dedup — produces stats so downstream can use them."""
    assert codes.shape[0] == ids.shape[0]
    seen: dict[bytes, int] = defaultdict(int)
    for row in codes:
        seen[row.tobytes()] += 1
    n_collisions = int(sum(c for c in seen.values() if c > 1) - sum(1 for c in seen.values() if c > 1))
    return ExtractedCodes(
        codes=codes,
        ids=ids,
        n_collisions=n_collisions,
        max_dedup_used=0,
        n_unique_full_codes=len(seen),
        has_dedup_token=False,
    )


def save_extracted_codes(
    out_dir: Path,
    by_split: dict[str, ExtractedCodes],
    run_meta: dict,
) -> None:
    """Save codes per split in a format compatible with the base RQ-VAE downstream."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    has_dedup_any = False
    for split, ec in by_split.items():
        np.save(out_dir / f"{split}_codes.npy", ec.codes)
        np.save(out_dir / f"{split}_user_ids.npy", ec.ids)
        summary[split] = {
            "n_users": int(ec.codes.shape[0]),
            "n_levels": int(ec.codes.shape[1]),
            "n_collisions": int(ec.n_collisions),
            "max_dedup_used": int(ec.max_dedup_used),
            "n_unique_full_codes": int(ec.n_unique_full_codes),
            "has_dedup_token": bool(ec.has_dedup_token),
        }
        has_dedup_any = has_dedup_any or ec.has_dedup_token

    import json

    (out_dir / "extraction.json").write_text(
        json.dumps(
            {**run_meta, "has_dedup_token": has_dedup_any, "splits": summary}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
