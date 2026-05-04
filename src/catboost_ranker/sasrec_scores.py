"""Split-aware SASRec-score provider for the P3 CatBoost reranker."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from ..data import REPO_ROOT, ItemIdMap


Split = Literal["train", "val", "test"]
_SPLITS: tuple[Split, ...] = ("train", "val", "test")


def _uid_stable_permutation(matrix: np.ndarray, permute_seed: int) -> np.ndarray:
    """Same permutation rule as ``interactions._apply_uid_stable_permutation``."""
    rng = np.random.default_rng(permute_seed)
    perm = rng.permutation(matrix.shape[0])
    return matrix[perm].copy()


class SasrecScoreProvider:
    """Holds split-aware SASRec-ID user vectors and computes ``sasrec_score``."""

    def __init__(
        self,
        run_name: str,
        all_uids: np.ndarray,
        item_id_map: ItemIdMap,
        *,
        permute_seed: int | None = None,
        base_dir: Path | None = None,
    ) -> None:
        base = (base_dir or REPO_ROOT / "artifacts" / "user_vectors") / run_name
        if not base.exists():
            raise FileNotFoundError(f"User vectors not found: {base}")

        self._run_name = run_name
        self.all_uids = np.asarray(all_uids, dtype=np.int64)
        self._uid_to_row: dict[int, int] = {
            int(u): i for i, u in enumerate(self.all_uids.tolist())
        }

        item_path = base / "item_matrix.npy"
        if not item_path.exists():
            raise FileNotFoundError(f"item_matrix.npy not found: {item_path}")
        item_matrix = np.load(item_path).astype(np.float32)
        if item_matrix.shape[0] != item_id_map.n_items:
            raise RuntimeError(
                f"SasrecScoreProvider: item_matrix has {item_matrix.shape[0]} "
                f"rows but item_id_map has {item_id_map.n_items} dense items."
            )
        self._item_matrix = item_matrix
        self._d_model = int(item_matrix.shape[1])

        self._user_matrices: dict[Split, np.ndarray] = {}
        self._present: dict[Split, np.ndarray] = {}
        for split in _SPLITS:
            vec_path = base / f"{split}_vecs.npy"
            uid_path = base / f"{split}_user_ids.npy"
            if not (vec_path.exists() and uid_path.exists()):
                raise FileNotFoundError(
                    f"SasrecScoreProvider: missing {split} artifact in {base} "
                    f"(expected {vec_path.name} and {uid_path.name})"
                )
            vecs = np.load(vec_path).astype(np.float32)
            uids = np.load(uid_path).astype(np.int64)
            if vecs.shape[0] != uids.shape[0]:
                raise RuntimeError(
                    f"SasrecScoreProvider: {split} vecs/uids shape mismatch: "
                    f"{vecs.shape[0]} vs {uids.shape[0]}"
                )
            if vecs.shape[1] != self._d_model:
                raise RuntimeError(
                    f"SasrecScoreProvider: {split}_vecs d={vecs.shape[1]} != "
                    f"item_matrix d={self._d_model}"
                )

            u_mat = np.zeros((self.all_uids.shape[0], self._d_model), dtype=np.float32)
            present = np.zeros(self.all_uids.shape[0], dtype=bool)
            for uid, vec in zip(uids.tolist(), vecs, strict=True):
                row = self._uid_to_row.get(int(uid))
                if row is None:
                    continue
                u_mat[row] = vec
                present[row] = True

            if permute_seed is not None:
                u_mat = _uid_stable_permutation(u_mat, permute_seed)
                present = _uid_stable_permutation(
                    present.astype(np.uint8), permute_seed
                ).astype(bool)

            self._user_matrices[split] = u_mat
            self._present[split] = present

    @property
    def item_matrix(self) -> np.ndarray:
        return self._item_matrix

    @property
    def d_model(self) -> int:
        return self._d_model

    def presence_mask(self, split: Split) -> np.ndarray:
        return self._present[split]

    def _check_split(self, split: Split) -> None:
        if split not in self._user_matrices:
            raise ValueError(
                f"SasrecScoreProvider: split must be one of {_SPLITS}, got {split!r}"
            )

    def _assert_present(self, split: Split, u_rows: np.ndarray) -> None:
        present = self._present[split]
        absent = ~present[u_rows]
        if absent.any():
            missing_rows = u_rows[absent]
            missing_uids = self.all_uids[missing_rows]
            preview = missing_uids[: min(5, missing_uids.shape[0])].tolist()
            raise RuntimeError(
                f"SasrecScoreProvider: split={split!r} requested for "
                f"{int(absent.sum())} uids absent from {split}_user_ids.npy. "
                f"First missing uids: {preview}"
            )

    def score(
        self,
        split: Split,
        u_rows: np.ndarray,
        i_dense_ids: np.ndarray,
    ) -> np.ndarray:
        """Per-pair raw inner product `<u_split, i>` for the requested split."""
        self._check_split(split)
        u = np.asarray(u_rows, dtype=np.int64)
        i = np.asarray(i_dense_ids, dtype=np.int64)
        if u.shape != i.shape:
            raise ValueError(
                f"SasrecScoreProvider.score: u/i shape mismatch {u.shape} vs {i.shape}"
            )
        if u.size == 0:
            return np.zeros(0, dtype=np.float32)
        self._assert_present(split, u)
        u_mat = self._user_matrices[split]
        return (u_mat[u] * self._item_matrix[i]).sum(axis=1).astype(np.float32)

    def score_full_catalog(
        self,
        split: Split,
        u_rows: np.ndarray,
    ) -> np.ndarray:
        """Full-catalog scores ``(B, n_items)`` for a block of users."""
        self._check_split(split)
        u = np.asarray(u_rows, dtype=np.int64)
        if u.size == 0:
            return np.zeros((0, self._item_matrix.shape[0]), dtype=np.float32)
        self._assert_present(split, u)
        u_mat = self._user_matrices[split]
        return (u_mat[u] @ self._item_matrix.T).astype(np.float32)
