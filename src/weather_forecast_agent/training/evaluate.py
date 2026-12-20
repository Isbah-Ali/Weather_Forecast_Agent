from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from weather_forecast_agent.training.dataset import TargetDataset


@dataclass(frozen=True)
class ModelResult:
    family: str
    model: Any
    validation_predictions: np.ndarray
    forecast_predictions: np.ndarray
    validation_metrics: dict[str, float]


def regression_metrics(
    actual: pd.Series | np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype="float64")
    predicted_values = np.asarray(predicted, dtype="float64")
    if actual_values.ndim != 1 or predicted_values.ndim != 1:
        raise ValueError("Regression metrics require one-dimensional values.")
    if len(actual_values) != len(predicted_values) or len(actual_values) < 2:
        raise ValueError("Regression metrics require at least two aligned values.")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Regression metrics cannot be computed with non-finite values.")

    return {
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "r2": float(r2_score(actual_values, predicted_values)),
    }


def evaluate_persistence_baseline(dataset: TargetDataset) -> dict[str, float]:
    return regression_metrics(
        dataset.validation_y,
        dataset.validation_baseline.to_numpy(dtype="float64"),
    )