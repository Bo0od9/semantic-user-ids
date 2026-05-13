from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from scripts.train_weak import _build_uid_stable_permutation
from src.weakmodels.models import NeuMFModel
from src.weakmodels.trainer import WeakTrainer, WeakTrainerConfig


def test_uid_stable_permutation_preserves_split_membership():
    user_ids_by_split = {
        "train": np.array([1, 2, 3, 4, 5], dtype=np.int64),
        "val": np.array([1, 2, 4], dtype=np.int64),
        "test": np.array([1, 3, 4, 6], dtype=np.int64),
    }
    donor_by_uid = _build_uid_stable_permutation(user_ids_by_split, seed=42)

    split_sets = {
        split: set(int(uid) for uid in user_ids)
        for split, user_ids in user_ids_by_split.items()
    }
    for uid, donor_uid in donor_by_uid.items():
        uid_membership = tuple(uid in split_sets[split] for split in ("train", "val", "test"))
        donor_membership = tuple(
            donor_uid in split_sets[split] for split in ("train", "val", "test")
        )
        assert uid_membership == donor_membership


def test_uid_stable_permutation_is_seed_deterministic():
    user_ids_by_split = {
        "train": np.arange(20, dtype=np.int64),
        "val": np.arange(0, 20, 2, dtype=np.int64),
        "test": np.arange(0, 20, 3, dtype=np.int64),
    }

    p1 = _build_uid_stable_permutation(user_ids_by_split, seed=7)
    p2 = _build_uid_stable_permutation(user_ids_by_split, seed=7)
    p3 = _build_uid_stable_permutation(user_ids_by_split, seed=8)

    assert p1 == p2
    assert p1 != p3


def _make_neumf_trainer(
    user_pos_csr: sp.csr_matrix, n_items: int, n_users: int, tmp_path: Path
) -> WeakTrainer:
    model = NeuMFModel(
        n_items=n_items,
        n_users=n_users,
        d_model=4,
        mlp_hidden=(8, 4),
        code_kind="none",
        code_D=2,
        code_K=4,
    )
    return WeakTrainer(
        model=model,
        loss_fn=None,
        eval_fn=lambda m: {"recall@10": 0.0},
        cfg=WeakTrainerConfig(
            epochs=1, lr=1e-3, weight_decay=0.0, grad_clip_norm=1.0,
            eval_every=0, early_stopping_patience=10,
            tuning_metric="recall@10", log_every=10,
            loss_kind="neumf_bce", neumf_n_neg=4,
        ),
        save_dir=tmp_path,
        device=torch.device("cpu"),
        n_items=n_items,
        user_positives_csr=user_pos_csr,
    )


def test_neumf_rejection_resample_excludes_user_positives(tmp_path):
    """After rejection-resample, no negative should remain in the user's positives."""
    n_items = 20
    n_users = 2
    user_pos_csr = sp.csr_matrix(
        (np.ones(3, dtype=np.int8), ([0, 0, 0], [5, 6, 7])),
        shape=(n_users, n_items),
    )
    trainer = _make_neumf_trainer(user_pos_csr, n_items, n_users, tmp_path)

    n_pos, k = 8, 4
    u_flat = torch.zeros(n_pos, dtype=torch.long)

    user0_positives = {5, 6, 7}
    for seed in range(20):
        np.random.seed(seed)
        torch.manual_seed(seed)
        negs_init = torch.randint(0, n_items, (n_pos, k), dtype=torch.long)
        negs_after = trainer._resample_negs_against_user_positives(
            negs_init.clone(), u_flat
        )
        residual = sum(
            1 for v in negs_after.flatten().tolist() if v in user0_positives
        )
        assert residual == 0, (
            f"seed={seed}: {residual} residual collisions; "
            f"negs={negs_after.flatten().tolist()}"
        )


def test_neumf_rejection_per_user_isolation(tmp_path):
    """Different users in the same batch get independent positive masks."""
    n_items = 30
    n_users = 3
    rows = [0, 0, 0, 1, 1]
    cols = [0, 1, 2, 10, 11]
    user_pos_csr = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_users, n_items),
    )
    trainer = _make_neumf_trainer(user_pos_csr, n_items, n_users, tmp_path)

    u_flat = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2], dtype=torch.long)
    np.random.seed(123)
    torch.manual_seed(123)
    negs_init = torch.randint(0, n_items, (8, 6), dtype=torch.long)
    negs_after = trainer._resample_negs_against_user_positives(
        negs_init.clone(), u_flat
    )

    user0_pos = {0, 1, 2}
    user1_pos = {10, 11}
    for r in range(4):
        for v in negs_after[r].tolist():
            assert v not in user0_pos, f"user 0 row {r}: collision on {v}"
    for r in range(4, 7):
        for v in negs_after[r].tolist():
            assert v not in user1_pos, f"user 1 row {r}: collision on {v}"
    assert torch.equal(negs_after[7], negs_init[7])


def test_neumf_rejection_noop_when_csr_is_none(tmp_path):
    """No CSR -> negs are returned untouched (legacy behaviour)."""
    n_items, n_users = 10, 1
    trainer = _make_neumf_trainer(
        sp.csr_matrix((n_users, n_items), dtype=np.int8),
        n_items, n_users, tmp_path,
    )
    trainer._user_positives_csr = None

    negs = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    u_flat = torch.zeros(1, dtype=torch.long)
    out = trainer._resample_negs_against_user_positives(negs.clone(), u_flat)
    assert torch.equal(out, negs)


def test_neumf_rejection_skips_users_without_train_history(tmp_path):
    """Users with empty CSR row should not crash and should keep all negs."""
    n_items, n_users = 10, 2
    user_pos_csr = sp.csr_matrix(
        (np.ones(2, dtype=np.int8), ([0, 0], [1, 2])),
        shape=(n_users, n_items),
    )
    trainer = _make_neumf_trainer(user_pos_csr, n_items, n_users, tmp_path)

    np.random.seed(1)
    negs = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.long)
    u_flat = torch.tensor([1, 1], dtype=torch.long)
    out = trainer._resample_negs_against_user_positives(negs.clone(), u_flat)
    assert torch.equal(out, negs)
