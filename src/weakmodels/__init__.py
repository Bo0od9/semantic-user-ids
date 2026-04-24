"""Weak base recommendation models with optional semantic user codes."""

from .models import (
    BPRMFModel,
    FPMCModel,
    MLPRankerModel,
    NeuMFModel,
    TwoTowerModel,
    build_model,
)
from .trainer import WeakTrainer, WeakTrainerConfig
from .dataset import build_user_id_map, WeakEvalDataset, WeakTrainDataset
from .eval_loop import evaluate_weak

__all__ = [
    "BPRMFModel",
    "FPMCModel",
    "MLPRankerModel",
    "NeuMFModel",
    "TwoTowerModel",
    "build_model",
    "WeakTrainer",
    "WeakTrainerConfig",
    "build_user_id_map",
    "WeakEvalDataset",
    "WeakTrainDataset",
    "evaluate_weak",
]
