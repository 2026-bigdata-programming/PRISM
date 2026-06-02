"""공용 유틸: 설정 로드, 시드 고정, 평가지표, 콜백.

무거운 의존성(TensorFlow 등)은 함수 내부에서 lazy import 하여,
전처리 단계에서 utils 를 import 할 때 TF 가 강제로 로드되지 않게 한다.
"""

from __future__ import annotations

import os
import random as python_random

import numpy as np
import yaml

from . import path as P


def load_config(config_path: str | None = None) -> dict:
    """config.yaml 로드."""
    path = config_path or P.CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(num_seed: int = 42) -> None:
    """numpy / random / (가능하면) torch·tensorflow 시드 고정."""
    np.random.seed(num_seed)
    python_random.seed(num_seed)
    os.environ["PYTHONHASHSEED"] = str(num_seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(num_seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(num_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(num_seed)
    except ImportError:
        pass


def evaluate_metrics(y_true, y_pred) -> dict:
    """MAE / MSE / RMSE / MAPE(%) 계산."""
    from sklearn.metrics import (
        mean_absolute_error,
        mean_absolute_percentage_error,
        mean_squared_error,
    )

    y_pred = np.asarray(y_pred).reshape(-1)
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
    }


def make_early_stopping():
    """학습 Early Stopping 콜백 (val_loss 기준)."""
    from tensorflow.keras.callbacks import EarlyStopping

    return EarlyStopping(
        monitor="val_loss",
        min_delta=0.001,
        patience=5,
        verbose=1,
        mode="min",
        restore_best_weights=True,
    )
