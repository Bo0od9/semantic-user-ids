"""Listwise / pairwise CatBoost ranker training (Optional 2 — Hard-negative"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoost, Pool


VALID_LISTWISE_LOSSES: tuple[str, ...] = ("YetiRank", "PairLogit")


@dataclasses.dataclass
class ListwiseCatBoostConfig:
    """Hyperparameters for the listwise CatBoost reranker."""

    iterations: int = 120
    depth: int = 6
    learning_rate: float = 0.08
    l2_leaf_reg: float = 3.0
    loss_function: str = "YetiRank"
    eval_metric: str = "NDCG:top=10;type=Base"
    od_type: str = "Iter"
    od_wait: int = 30
    random_seed: int = 42
    verbose: int = 30
    thread_count: int = -1


def _check_groups_contiguous(group_ids: np.ndarray) -> None:
    """Fail fast if rows of the same group are not contiguous."""
    if group_ids.size == 0:
        return
    diff = np.diff(group_ids)
    n_runs = 1 + int((diff != 0).sum())
    n_unique = int(np.unique(group_ids).size)
    if n_runs != n_unique:
        raise RuntimeError(
            f"group_ids are not contiguous: {n_runs} contiguous runs but "
            f"{n_unique} unique group ids. CatBoost Pool requires same-"
            "group rows to form a single block."
        )


def train_listwise_ranker(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    group_ids_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    group_ids_val: np.ndarray,
    cat_feature_indices: list[int],
    cfg: ListwiseCatBoostConfig,
    out_dir: Path,
) -> CatBoost:
    """Fit a listwise / pairwise CatBoost ranker with early stopping."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if cfg.loss_function not in VALID_LISTWISE_LOSSES:
        raise ValueError(
            f"loss_function must be one of {VALID_LISTWISE_LOSSES} for the "
            f"listwise trainer, got {cfg.loss_function!r}"
        )

    _check_groups_contiguous(np.asarray(group_ids_train, dtype=np.int64))
    _check_groups_contiguous(np.asarray(group_ids_val, dtype=np.int64))

    train_pool = Pool(
        X_train,
        label=y_train,
        group_id=group_ids_train,
        cat_features=cat_feature_indices,
    )
    val_pool = Pool(
        X_val,
        label=y_val,
        group_id=group_ids_val,
        cat_features=cat_feature_indices,
    )

    model = CatBoost(
        params={
            "iterations": cfg.iterations,
            "depth": cfg.depth,
            "learning_rate": cfg.learning_rate,
            "l2_leaf_reg": cfg.l2_leaf_reg,
            "loss_function": cfg.loss_function,
            "eval_metric": cfg.eval_metric,
            "od_type": cfg.od_type,
            "od_wait": cfg.od_wait,
            "random_seed": cfg.random_seed,
            "thread_count": cfg.thread_count,
            "verbose": cfg.verbose,
            "train_dir": str(out_dir / "catboost_info"),
        }
    )
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    model.save_model(str(out_dir / "model.cbm"))
    return model


__all__ = [
    "ListwiseCatBoostConfig",
    "VALID_LISTWISE_LOSSES",
    "train_listwise_ranker",
]
