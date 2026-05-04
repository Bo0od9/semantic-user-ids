"""CatBoost binary-classification trainer."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, Pool


@dataclasses.dataclass
class CatBoostTrainerConfig:
    iterations: int = 200
    depth: int = 6
    learning_rate: float = 0.05
    l2_leaf_reg: float = 3.0
    loss_function: str = "Logloss"
    eval_metric: str = "Logloss"
    od_type: str = "Iter"
    od_wait: int = 30
    random_seed: int = 42
    verbose: int = 50
    thread_count: int = -1


def train_catboost_ranker(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cat_feature_indices: list[int],
    cfg: CatBoostTrainerConfig,
    out_dir: Path,
) -> CatBoostClassifier:
    """Fit a ``CatBoostClassifier`` with early stopping on the val pool."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_pool = Pool(X_train, label=y_train, cat_features=cat_feature_indices)
    val_pool = Pool(X_val, label=y_val, cat_features=cat_feature_indices)

    model = CatBoostClassifier(
        iterations=cfg.iterations,
        depth=cfg.depth,
        learning_rate=cfg.learning_rate,
        l2_leaf_reg=cfg.l2_leaf_reg,
        loss_function=cfg.loss_function,
        eval_metric=cfg.eval_metric,
        od_type=cfg.od_type,
        od_wait=cfg.od_wait,
        random_seed=cfg.random_seed,
        thread_count=cfg.thread_count,
        verbose=cfg.verbose,
        train_dir=str(out_dir / "catboost_info"),
    )
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    model.save_model(str(out_dir / "model.cbm"))
    return model
