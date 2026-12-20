import logging
from dataclasses import dataclass
from typing import Any

import hopsworks
import pandas as pd

from weather_forecast_agent.config import Settings
from weather_forecast_agent.training.dataset import (
    PreparedTrainingData,
    TargetDataset,
    prepare_training_data,
    read_feature_data,
)
from weather_forecast_agent.training.evaluate import (
    ModelResult,
    evaluate_persistence_baseline,
)
from weather_forecast_agent.training.registry import register_if_improved
from weather_forecast_agent.training.train_classical import train_random_forest
from weather_forecast_agent.training.train_lstm import train_lstm
from weather_forecast_agent.training.train_statistical import train_sarimax


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingRunSummary:
    metrics: pd.DataFrame
    skipped_targets: dict[str, str]
    promoted_models: dict[str, str | None]


def _train_candidates(dataset: TargetDataset) -> tuple[ModelResult, ...]:
    return (
        train_sarimax(dataset),
        train_random_forest(dataset),
        train_lstm(dataset),
    )


def _metrics_row(
    target: str,
    family: str,
    metrics: dict[str, float],
    baseline_rmse: float,
    training_rows: int,
    validation_rows: int,
    forecast_rows: int,
) -> dict[str, str | float | int]:
    return {
        "target": target,
        "model_family": family,
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "baseline_rmse": baseline_rmse,
        "training_rows": training_rows,
        "validation_rows": validation_rows,
        "forecast_rows": forecast_rows,
    }


def _run_target_training(
    prepared: PreparedTrainingData,
    model_registry: Any,
) -> TrainingRunSummary:
    rows: list[dict[str, str | float | int]] = []
    promoted_models: dict[str, str | None] = {}
    for target, dataset in prepared.targets.items():
        baseline_metrics = evaluate_persistence_baseline(dataset)
        rows.append(
            _metrics_row(
                target,
                "persistence_baseline",
                baseline_metrics,
                baseline_metrics["rmse"],
                len(dataset.train_y),
                len(dataset.validation_y),
                len(dataset.forecast_x),
            )
        )

        candidates = _train_candidates(dataset)
        for candidate in candidates:
            rows.append(
                _metrics_row(
                    target,
                    candidate.family,
                    candidate.validation_metrics,
                    baseline_metrics["rmse"],
                    len(dataset.train_y),
                    len(dataset.validation_y),
                    len(candidate.forecast_predictions),
                )
            )
        winner = min(candidates, key=lambda item: item.validation_metrics["rmse"])
        was_promoted = register_if_improved(
            model_registry=model_registry,
            target=target,
            result=winner,
            baseline_metrics=baseline_metrics,
            training_rows=len(dataset.train_y),
            validation_rows=len(dataset.validation_y),
            forecast_rows=len(winner.forecast_predictions),
        )
        promoted_models[target] = winner.family if was_promoted else None
        if was_promoted:
            logger.info("Registered improved %s model for %s", winner.family, target)
        else:
            logger.info(
                "No candidate for %s beat both persistence and the registered model",
                target,
            )

    return TrainingRunSummary(
        metrics=pd.DataFrame(rows),
        skipped_targets=prepared.skipped_targets,
        promoted_models=promoted_models,
    )


def run_training(settings: Settings | None = None) -> TrainingRunSummary:
    settings = settings or Settings.from_env()
    if not settings.hopsworks_project or not settings.hopsworks_api_key:
        raise ValueError(
            "HOPSWORKS_PROJECT and HOPSWORKS_API_KEY are required for training."
        )

    project = hopsworks.login(
        project=settings.hopsworks_project,
        api_key_value=settings.hopsworks_api_key,
        engine="python",
    )
    try:
        feature_data = read_feature_data(project.get_feature_store())
        prepared = prepare_training_data(feature_data, settings.city_name)
        for target, reason in prepared.skipped_targets.items():
            logger.info("Skipping target %s: %s", target, reason)
        return _run_target_training(
            prepared,
            project.get_model_registry(),
        )
    finally:
        hopsworks.logout()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )
    summary = run_training()
    print(summary.metrics.to_string(index=False))
    for target, family in summary.promoted_models.items():
        logger.info(
            "%s: %s",
            target,
            f"registered {family}" if family else "no promotion",
        )


if __name__ == "__main__":
    main()