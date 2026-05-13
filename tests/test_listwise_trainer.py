from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.catboost_ranker.listwise_trainer import (
    ListwiseCatBoostConfig,
    VALID_LISTWISE_LOSSES,
    train_listwise_ranker,
)


def _synthetic_frame(
    n_groups: int = 16,
    group_size: int = 5,
    n_features: int = 4,
    seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build a (n_groups × group_size) frame where the positive is linearly"""
    rng = np.random.default_rng(seed)
    rows = []
    labels = []
    group_ids = []
    for g in range(n_groups):
        feats_neg = rng.standard_normal((group_size - 1, n_features))
        feats_pos = rng.standard_normal((1, n_features))
        feats_pos[0, 0] += 5.0
        block = np.vstack([feats_pos, feats_neg])
        block_labels = np.zeros(group_size, dtype=np.float32)
        block_labels[0] = 1.0
        rows.append(block)
        labels.append(block_labels)
        group_ids.extend([g] * group_size)
    X = np.vstack(rows)
    y = np.concatenate(labels)
    df = pd.DataFrame(X, columns=[f"f_{k}" for k in range(n_features)])
    return df, y, np.array(group_ids, dtype=np.int64)


@pytest.mark.parametrize("loss_function", list(VALID_LISTWISE_LOSSES))
def test_train_listwise_smoke(loss_function: str, tmp_path: Path):
    X_tr, y_tr, g_tr = _synthetic_frame(n_groups=24, group_size=5, seed=42)
    X_va, y_va, g_va = _synthetic_frame(n_groups=8, group_size=5, seed=43)

    cfg = ListwiseCatBoostConfig(
        iterations=20,
        depth=4,
        learning_rate=0.1,
        loss_function=loss_function,
        eval_metric="NDCG:top=1;type=Base",
        od_type="Iter",
        od_wait=10,
        random_seed=0,
        verbose=0,
    )
    model = train_listwise_ranker(
        X_train=X_tr, y_train=y_tr, group_ids_train=g_tr,
        X_val=X_va, y_val=y_va, group_ids_val=g_va,
        cat_feature_indices=[],
        cfg=cfg,
        out_dir=tmp_path,
    )
    pred = model.predict(X_va)
    assert pred.shape == (X_va.shape[0],)

    pred = np.asarray(pred).reshape(-1, 5)
    order = np.argsort(-pred, axis=1, kind="stable")
    rank_of_pos = np.argmax(order == 0, axis=1)
    assert rank_of_pos.mean() < 2.5


def test_contiguous_groups_guard(tmp_path: Path):
    """Non-contiguous group_ids must raise before CatBoost is touched."""
    X = pd.DataFrame(np.random.RandomState(0).randn(6, 2), columns=["a", "b"])
    y = np.array([1, 0, 1, 0, 1, 0], dtype=np.float32)
    bad_groups = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    cfg = ListwiseCatBoostConfig(
        iterations=5, depth=2, loss_function="YetiRank",
        eval_metric="NDCG:top=1;type=Base", od_wait=2, verbose=0,
    )
    with pytest.raises(RuntimeError):
        train_listwise_ranker(
            X_train=X, y_train=y, group_ids_train=bad_groups,
            X_val=X, y_val=y, group_ids_val=bad_groups,
            cat_feature_indices=[], cfg=cfg, out_dir=tmp_path,
        )


def test_unsupported_loss_function_raises(tmp_path: Path):
    X_tr, y_tr, g_tr = _synthetic_frame(n_groups=4, group_size=3, seed=0)
    cfg = ListwiseCatBoostConfig(
        iterations=5, depth=2, loss_function="Logloss",
        eval_metric="Logloss", od_wait=2, verbose=0,
    )
    with pytest.raises(ValueError):
        train_listwise_ranker(
            X_train=X_tr, y_train=y_tr, group_ids_train=g_tr,
            X_val=X_tr, y_val=y_tr, group_ids_val=g_tr,
            cat_feature_indices=[], cfg=cfg, out_dir=tmp_path,
        )
