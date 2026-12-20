import json
import math
import tempfile
from pathlib import Path
from typing import Any

import joblib
import torch

from weather_forecast_agent.training.evaluate import ModelResult


def should_promote(
    candidate_rmse: float,
    baseline_rmse: float,
    current_rmse: float | None,
) -> bool:
    if not math.isfinite(candidate_rmse) or not math.isfinite(baseline_rmse):
        return False
    if candidate_rmse >= baseline_rmse:
        return False
    return current_rmse is None or (
        math.isfinite(current_rmse) and candidate_rmse < current_rmse
    )


def _save_artifacts(result: ModelResult, artifact_dir: Path) -> None:
    if result.family == "pytorch_lstm":
        torch.save(result.model["state_dict"], artifact_dir / "model_state.pt")
        joblib.dump(
            result.model["preprocessor"],
            artifact_dir / "preprocessor.joblib",
        )
        metadata = {
            "family": result.family,
            "input_size": result.model["input_size"],
            "hidden_size": result.model["hidden_size"],
            "lookback_hours": result.model["lookback_hours"],
            "feature_columns": list(result.model["feature_columns"]),
        }
        with (artifact_dir / "model_metadata.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(metadata, file, indent=2)
    else:
        joblib.dump(result.model, artifact_dir / "model.joblib")


def register_if_improved(
    model_registry: Any,
    target: str,
    result: ModelResult,
    baseline_metrics: dict[str, float],
    training_rows: int,
    validation_rows: int,
    forecast_rows: int,
) -> bool:
    model_name = f"weather_forecast_{target}_24h"
    current_model = model_registry.get_best_model(
        name=model_name,
        metric="validation_rmse",
        direction="min",
    )
    current_rmse = (
        float(current_model.training_metrics["validation_rmse"])
        if current_model is not None
        and current_model.training_metrics
        and "validation_rmse" in current_model.training_metrics
        else None
    )
    candidate_rmse = result.validation_metrics["rmse"]
    if not should_promote(
        candidate_rmse,
        baseline_metrics["rmse"],
        current_rmse,
    ):
        return False

    metrics: dict[str, int | float] = {
        "validation_rmse": candidate_rmse,
        "validation_mae": result.validation_metrics["mae"],
        "validation_r2": result.validation_metrics["r2"],
        "baseline_rmse": baseline_metrics["rmse"],
        "baseline_mae": baseline_metrics["mae"],
        "baseline_r2": baseline_metrics["r2"],
        "training_rows": training_rows,
        "validation_rows": validation_rows,
        "forecast_rows": forecast_rows,
        "horizon_hours": 24,
    }
    description = (
        f"24-hour {target} forecast; {result.family}; "
        "promoted only after beating persistence and the registered model."
    )
    with tempfile.TemporaryDirectory(prefix="weather-model-") as directory:
        artifact_dir = Path(directory)
        _save_artifacts(result, artifact_dir)
        registered_model = model_registry.python.create_model(
            name=model_name,
            metrics=metrics,
            description=description,
        )
        registered_model.save(str(artifact_dir))
    return True