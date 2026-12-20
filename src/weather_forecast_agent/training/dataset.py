from dataclasses import dataclass
from typing import Any

import pandas as pd


FORECAST_HORIZON = pd.Timedelta(hours=24)
SEQUENCE_LENGTH_HOURS = 24
VALIDATION_FRACTION = 0.2
MIN_TRAINING_SAMPLES = 48
MIN_VALIDATION_SAMPLES = 24
TARGET_COLUMNS = (
    "aqi",
    "temp_c",
    "precipitation_1h_mm",
    "rain_probability",
    "humidity_pct",
    "uv_index",
    "wind_speed_mps",
    "wind_direction_deg",
)


@dataclass(frozen=True)
class TargetDataset:
    target: str
    feature_columns: tuple[str, ...]
    feature_history: pd.DataFrame
    train_x: pd.DataFrame
    train_y: pd.Series
    train_baseline: pd.Series
    train_timestamps: pd.DatetimeIndex
    validation_x: pd.DataFrame
    validation_y: pd.Series
    validation_baseline: pd.Series
    validation_timestamps: pd.DatetimeIndex
    forecast_x: pd.DataFrame
    forecast_timestamps: pd.DatetimeIndex


@dataclass(frozen=True)
class PreparedTrainingData:
    targets: dict[str, TargetDataset]
    skipped_targets: dict[str, str]


def read_feature_data(feature_store: Any) -> pd.DataFrame:
    feature_group = feature_store.get_feature_group(
        name="weather_features",
        version=1,
    )
    frame = feature_group.read(online=False, dataframe_type="pandas")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("weather_features.read() did not return a pandas DataFrame.")
    if frame.empty:
        raise ValueError("The weather_features Feature Group contains no rows.")
    return frame


def _numeric_features(frame: pd.DataFrame) -> pd.DataFrame:
    columns = frame.select_dtypes(include=["number", "bool"]).columns
    if len(columns) == 0:
        raise ValueError("Feature Group has no numeric or boolean feature columns.")
    numeric = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    return numeric.astype("float64")


def _has_complete_sequence(
    timestamp: pd.Timestamp, available_times: pd.DatetimeIndex
) -> bool:
    required_times = pd.date_range(
        end=timestamp,
        periods=SEQUENCE_LENGTH_HOURS,
        freq="h",
    )
    return required_times.isin(available_times).all()


def _make_target_dataset(
    frame: pd.DataFrame,
    numeric_features: pd.DataFrame,
    target: str,
) -> tuple[TargetDataset | None, str | None]:
    if target not in frame:
        return None, f"target column {target!r} is absent"

    current_values = pd.to_numeric(frame[target], errors="coerce")
    if not current_values.notna().any():
        return None, "no observed target labels"

    imputed_column = f"{target}_was_imputed"
    stale_column = "aqi_is_stale" if target == "aqi" else "weather_is_stale"
    target_is_valid = pd.Series(True, index=frame.index)
    if imputed_column in frame:
        target_is_valid &= ~frame[imputed_column].fillna(False).astype(bool)
    if stale_column in frame:
        target_is_valid &= ~frame[stale_column].fillna(False).astype(bool)

    city_times = frame[["city", "timestamp_utc"]].copy()
    city_times[target] = current_values.to_numpy()
    city_times["target_is_valid"] = target_is_valid.to_numpy()
    future_values = city_times[
        ["city", "timestamp_utc", target, "target_is_valid"]
    ].copy()
    future_values["timestamp_utc"] -= FORECAST_HORIZON
    future_values.rename(
        columns={
            target: "target_value",
            "target_is_valid": "future_target_is_valid",
        },
        inplace=True,
    )
    samples = city_times.merge(
        future_values,
        on=["city", "timestamp_utc"],
        how="left",
        validate="one_to_one",
    )

    latest_time = frame["timestamp_utc"].max()
    forecast_cutoff = latest_time - FORECAST_HORIZON
    forecast_timestamps = pd.DatetimeIndex(
        frame.loc[frame["timestamp_utc"] > forecast_cutoff, "timestamp_utc"]
    )

    available_times = pd.DatetimeIndex(frame["timestamp_utc"])
    labeled = samples.loc[
        samples[target].notna()
        & samples["target_value"].notna()
        & samples["target_is_valid"]
        & samples["future_target_is_valid"]
        & (samples["timestamp_utc"] <= forecast_cutoff)
    ].copy()
    complete_sequence_mask = labeled["timestamp_utc"].map(
        lambda timestamp: _has_complete_sequence(timestamp, available_times)
    )
    labeled = labeled.loc[complete_sequence_mask].sort_values("timestamp_utc")

    split_at = int(len(labeled) * (1 - VALIDATION_FRACTION))
    if split_at < MIN_TRAINING_SAMPLES:
        return None, (
            f"only {split_at} eligible training rows; "
            f"at least {MIN_TRAINING_SAMPLES} are required"
        )
    if len(labeled) - split_at < MIN_VALIDATION_SAMPLES:
        return None, (
            f"only {len(labeled) - split_at} validation rows; "
            f"at least {MIN_VALIDATION_SAMPLES} are required"
        )

    train_rows = labeled.iloc[:split_at]
    validation_rows = labeled.iloc[split_at:]
    feature_columns = tuple(
        column
        for column in numeric_features.columns
        if numeric_features.loc[
            train_rows["timestamp_utc"], column
        ].notna().any()
    )
    if not feature_columns:
        return None, "no numeric features have values in the training partition"

    feature_history = numeric_features.loc[:, feature_columns].copy()
    feature_history.index = pd.DatetimeIndex(frame["timestamp_utc"])

    train_timestamps = pd.DatetimeIndex(train_rows["timestamp_utc"])
    validation_timestamps = pd.DatetimeIndex(validation_rows["timestamp_utc"])
    train_x = feature_history.loc[train_timestamps]
    validation_x = feature_history.loc[validation_timestamps]
    forecast_x = feature_history.loc[forecast_timestamps]

    dataset = TargetDataset(
        target=target,
        feature_columns=feature_columns,
        feature_history=feature_history,
        train_x=train_x,
        train_y=pd.Series(
            train_rows["target_value"].to_numpy(dtype="float64"),
            index=train_timestamps,
            name=target,
        ),
        train_baseline=pd.Series(
            train_rows[target].to_numpy(dtype="float64"),
            index=train_timestamps,
            name=f"{target}_baseline",
        ),
        train_timestamps=train_timestamps,
        validation_x=validation_x,
        validation_y=pd.Series(
            validation_rows["target_value"].to_numpy(dtype="float64"),
            index=validation_timestamps,
            name=target,
        ),
        validation_baseline=pd.Series(
            validation_rows[target].to_numpy(dtype="float64"),
            index=validation_timestamps,
            name=f"{target}_baseline",
        ),
        validation_timestamps=validation_timestamps,
        forecast_x=forecast_x,
        forecast_timestamps=forecast_timestamps,
    )
    return dataset, None


def prepare_training_data(
    frame: pd.DataFrame,
    city_name: str,
) -> PreparedTrainingData:
    if frame.empty:
        raise ValueError("Cannot prepare training data from an empty Feature Group.")
    if "timestamp_utc" not in frame or "city" not in frame:
        raise ValueError("Feature Group rows must include city and timestamp_utc.")

    prepared = frame.copy()
    prepared["timestamp_utc"] = pd.to_datetime(
        prepared["timestamp_utc"], utc=True, errors="raise"
    )
    if prepared["timestamp_utc"].isna().any():
        raise ValueError("Feature Group rows contain missing timestamp_utc values.")
    prepared = prepared.loc[prepared["city"] == city_name]
    if prepared.empty:
        raise ValueError(f"No weather_features rows found for city {city_name!r}.")
    prepared = (
        prepared.drop_duplicates(["city", "timestamp_utc"], keep="last")
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    numeric_features = _numeric_features(prepared)
    numeric_features.index = pd.DatetimeIndex(prepared["timestamp_utc"])
    targets: dict[str, TargetDataset] = {}
    skipped_targets: dict[str, str] = {}
    for target in TARGET_COLUMNS:
        dataset, reason = _make_target_dataset(prepared, numeric_features, target)
        if dataset is None:
            skipped_targets[target] = reason or "not enough data"
        else:
            targets[target] = dataset

    if not targets:
        details = "; ".join(
            f"{target}: {reason}" for target, reason in skipped_targets.items()
        )
        raise ValueError(f"No targets have enough usable training data. {details}")

    return PreparedTrainingData(targets, skipped_targets)