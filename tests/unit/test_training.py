from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from weather_forecast_agent.config import Settings
from weather_forecast_agent.training.dataset import (
    TARGET_COLUMNS,
    prepare_training_data,
    read_feature_data,
)
from weather_forecast_agent.training.evaluate import (
    ModelResult,
    evaluate_persistence_baseline,
    regression_metrics,
)
from weather_forecast_agent.training.registry import (
    register_if_improved,
    should_promote,
)
from weather_forecast_agent.training.train_classical import train_random_forest
from weather_forecast_agent.training.train_lstm import train_lstm
from weather_forecast_agent.training.train_statistical import train_sarimax


def _feature_frame(row_count: int = 200) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2026-01-01",
        periods=row_count,
        freq="h",
        tz="UTC",
    )
    frame = pd.DataFrame(
        {
            "city": "Test City",
            "timestamp_utc": timestamps,
            "hour_signal": np.sin(np.arange(row_count) / 24),
            "humidity_signal": np.arange(row_count, dtype="float64") % 70,
        }
    )
    for offset, target in enumerate(TARGET_COLUMNS):
        frame[target] = (
            np.nan
            if target == "rain_probability"
            else np.arange(row_count, dtype="float64") + offset
        )
    return frame


def test_training_data_uses_exact_24_hour_labels_and_forecast_holdout() -> None:
    prepared = prepare_training_data(_feature_frame(), "Test City")
    dataset = prepared.targets["aqi"]

    assert dataset.train_y.iloc[0] == 47 + TARGET_COLUMNS.index("aqi")
    assert dataset.train_baseline.iloc[0] == 23 + TARGET_COLUMNS.index("aqi")
    assert dataset.train_timestamps.max() < dataset.validation_timestamps.min()
    assert len(dataset.forecast_timestamps) == 24
    assert dataset.validation_timestamps.max() <= pd.Timestamp(
        "2026-01-08 07:00:00+00:00"
    )
    assert "rain_probability" not in prepared.targets
    assert prepared.skipped_targets["rain_probability"] == "no observed target labels"


def test_training_data_does_not_shift_labels_across_a_missing_hour() -> None:
    frame = _feature_frame()
    removed_timestamp = frame.loc[80, "timestamp_utc"]
    frame = frame.drop(index=80).reset_index(drop=True)

    dataset = prepare_training_data(frame, "Test City").targets["aqi"]
    eligible_times = dataset.train_timestamps.append(dataset.validation_timestamps)

    assert removed_timestamp - pd.Timedelta(hours=24) not in eligible_times


@pytest.mark.parametrize(
    ("flag_column", "target", "flagged_row"),
    [
        ("aqi_was_imputed", "aqi", 80),
        ("aqi_is_stale", "aqi", 80),
        ("weather_is_stale", "temp_c", 80),
    ],
)
def test_training_data_excludes_imputed_or_stale_target_values(
    flag_column: str,
    target: str,
    flagged_row: int,
) -> None:
    frame = _feature_frame()
    frame[flag_column] = False
    frame.loc[flagged_row, flag_column] = True

    dataset = prepare_training_data(frame, "Test City").targets[target]
    eligible_times = dataset.train_timestamps.append(dataset.validation_timestamps)

    assert frame.loc[flagged_row, "timestamp_utc"] not in eligible_times
    assert (
        frame.loc[flagged_row, "timestamp_utc"] - pd.Timedelta(hours=24)
        not in eligible_times
    )


def test_training_data_filters_other_cities_before_alignment() -> None:
    frame = _feature_frame()
    other_city = frame.copy()
    other_city["city"] = "Other City"
    other_city["aqi"] += 10_000
    prepared = prepare_training_data(
        pd.concat([frame, other_city], ignore_index=True),
        "Test City",
    )

    assert prepared.targets["aqi"].train_y.iloc[0] == 47
    assert prepared.targets["aqi"].train_y.max() < 1_000


def test_feature_group_reader_uses_offline_pandas_data() -> None:
    feature_group = Mock()
    feature_group.read.return_value = _feature_frame()
    feature_store = Mock()
    feature_store.get_feature_group.return_value = feature_group

    result = read_feature_data(feature_store)

    feature_store.get_feature_group.assert_called_once_with(
        name="weather_features",
        version=1,
    )
    feature_group.read.assert_called_once_with(
        online=False,
        dataframe_type="pandas",
    )
    assert len(result) == 200


def test_regression_metrics_reject_non_finite_predictions() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        regression_metrics(np.array([1.0, 2.0]), np.array([1.0, np.nan]))


def test_persistence_baseline_uses_origin_value() -> None:
    dataset = prepare_training_data(_feature_frame(), "Test City").targets["aqi"]

    metrics = evaluate_persistence_baseline(dataset)

    assert metrics["rmse"] == pytest.approx(24.0)
    assert metrics["mae"] == pytest.approx(24.0)


def test_three_model_families_return_validation_and_forecast_predictions() -> None:
    dataset = prepare_training_data(_feature_frame(180), "Test City").targets["aqi"]

    results = (
        train_sarimax(dataset),
        train_random_forest(dataset),
        train_lstm(dataset, epochs=2, patience=2),
    )

    for result in results:
        assert len(result.validation_predictions) == len(dataset.validation_y)
        assert len(result.forecast_predictions) == 24
        assert np.isfinite(result.validation_predictions).all()
        assert set(result.validation_metrics) == {"rmse", "mae", "r2"}


def test_lstm_skips_recent_forecasts_without_a_complete_hourly_window() -> None:
    frame = _feature_frame(180).drop(index=175).reset_index(drop=True)
    dataset = prepare_training_data(frame, "Test City").targets["aqi"]

    result = train_lstm(dataset, epochs=2, patience=2)

    assert len(result.forecast_predictions) < len(dataset.forecast_timestamps)
    assert np.isfinite(result.forecast_predictions).all()


def test_lstm_builds_windows_by_timestamp_not_frame_row_order() -> None:
    dataset = prepare_training_data(_feature_frame(180), "Test City").targets["aqi"]
    shuffled_history = dataset.feature_history.sample(frac=1, random_state=7)
    dataset = replace(dataset, feature_history=shuffled_history)

    result = train_lstm(dataset, epochs=2, patience=2)

    assert len(result.validation_predictions) == len(dataset.validation_y)
    assert len(result.forecast_predictions) == 24


def test_lstm_uses_hourly_timestamps_when_history_has_off_hour_rows() -> None:
    frame = _feature_frame(180)
    extra_row = frame.iloc[[80]].copy()
    extra_row["timestamp_utc"] += pd.Timedelta(minutes=30)
    frame = pd.concat([frame, extra_row], ignore_index=True)
    dataset = prepare_training_data(frame, "Test City").targets["aqi"]

    result = train_lstm(dataset, epochs=2, patience=2)

    assert len(result.validation_predictions) == len(dataset.validation_y)
    assert len(result.forecast_predictions) == 24


@pytest.mark.parametrize(
    ("candidate", "baseline", "current", "expected"),
    [
        (1.0, 2.0, None, True),
        (2.0, 2.0, None, False),
        (1.5, 2.0, 1.4, False),
        (float("nan"), 2.0, None, False),
    ],
)
def test_promotion_requires_beating_baseline_and_current_model(
    candidate: float,
    baseline: float,
    current: float | None,
    expected: bool,
) -> None:
    assert should_promote(candidate, baseline, current) is expected


def test_registration_saves_candidate_only_when_it_beats_baseline_and_registry() -> None:
    registered_model = Mock()
    model_registry = Mock()
    model_registry.get_best_model.return_value = None
    model_registry.python.create_model.return_value = registered_model
    candidate = ModelResult(
        family="random_forest",
        model={"artifact": "value"},
        validation_predictions=np.array([1.0, 2.0]),
        forecast_predictions=np.array([3.0]),
        validation_metrics={"rmse": 1.0, "mae": 0.8, "r2": 0.9},
    )

    promoted = register_if_improved(
        model_registry,
        target="aqi",
        result=candidate,
        baseline_metrics={"rmse": 2.0, "mae": 1.8, "r2": 0.2},
        training_rows=100,
        validation_rows=30,
        forecast_rows=24,
    )

    assert promoted
    model_registry.get_best_model.assert_called_once_with(
        name="weather_forecast_aqi_24h",
        metric="validation_rmse",
        direction="min",
    )
    model_registry.python.create_model.assert_called_once()
    registration_kwargs = model_registry.python.create_model.call_args.kwargs
    assert registration_kwargs["metrics"]["horizon_hours"] == 24
    assert "tags" not in registration_kwargs
    assert "aqi" in registration_kwargs["description"]
    assert "random_forest" in registration_kwargs["description"]
    registered_model.save.assert_called_once()


def test_lstm_registration_saves_weights_and_preprocessing_metadata() -> None:
    registered_model = Mock()
    model_registry = Mock()
    model_registry.get_best_model.return_value = None
    model_registry.python.create_model.return_value = registered_model
    candidate = ModelResult(
        family="pytorch_lstm",
        model={
            "state_dict": {"weight": torch.tensor([1.0])},
            "input_size": 1,
            "hidden_size": 32,
            "lookback_hours": 24,
            "preprocessor": object(),
            "feature_columns": ("aqi",),
        },
        validation_predictions=np.array([1.0, 2.0]),
        forecast_predictions=np.array([3.0]),
        validation_metrics={"rmse": 1.0, "mae": 0.8, "r2": 0.9},
    )

    promoted = register_if_improved(
        model_registry,
        target="aqi",
        result=candidate,
        baseline_metrics={"rmse": 2.0, "mae": 1.8, "r2": 0.2},
        training_rows=100,
        validation_rows=30,
        forecast_rows=24,
    )

    assert promoted
    registered_model.save.assert_called_once()


def test_training_entrypoint_reads_hopsworks_and_closes_session(monkeypatch) -> None:
    from scripts import run_training as training_script

    project = Mock()
    model_registry = Mock()
    project.get_model_registry.return_value = model_registry
    settings = Settings(
        aqicn_token="",
        aqicn_station_uid="",
        openweather_api_key="",
        city_name="Test City",
        latitude=0.0,
        longitude=0.0,
        timezone="UTC",
        aqi_max_age_hours=3.0,
        weather_max_age_hours=2.0,
        hopsworks_project="test-project",
        hopsworks_api_key="test-key",
    )
    candidate = ModelResult(
        family="random_forest",
        model={"artifact": "value"},
        validation_predictions=np.ones(31),
        forecast_predictions=np.ones(24),
        validation_metrics={"rmse": 1.0, "mae": 1.0, "r2": 0.0},
    )
    login = Mock(return_value=project)
    logout = Mock()
    monkeypatch.setattr(training_script.hopsworks, "login", login)
    monkeypatch.setattr(training_script.hopsworks, "logout", logout)
    monkeypatch.setattr(
        training_script,
        "read_feature_data",
        Mock(return_value=_feature_frame()),
    )
    monkeypatch.setattr(
        training_script,
        "_train_candidates",
        Mock(return_value=(candidate,)),
    )
    monkeypatch.setattr(
        training_script,
        "register_if_improved",
        Mock(return_value=True),
    )

    summary = training_script.run_training(settings)

    login.assert_called_once_with(
        project="test-project",
        api_key_value="test-key",
        engine="python",
    )
    logout.assert_called_once_with()
    project.get_feature_store.assert_called_once_with()
    project.get_model_registry.assert_called_once_with()
    assert summary.promoted_models["aqi"] == "random_forest"
    assert len(summary.metrics) == 2 * len(summary.promoted_models)
