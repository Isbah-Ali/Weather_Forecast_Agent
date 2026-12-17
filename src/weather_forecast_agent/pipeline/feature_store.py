from typing import Any

import pandas as pd


DATETIME_COLUMNS = (
    "timestamp_utc",
    "aqi_observed_at_utc",
    "weather_observed_at_utc",
)
STRING_COLUMNS = (
    "city",
    "aqicn_station",
    "aqi_status",
    "weather_status",
    "source_errors",
)


def _prepare_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Cannot write an empty DataFrame to Hopsworks.")
    if "city" not in frame or "timestamp_utc" not in frame:
        raise ValueError("Feature Store rows must include city and timestamp_utc.")

    prepared = frame.copy()
    prepared["timestamp_utc"] = pd.to_datetime(
        prepared["timestamp_utc"], utc=True, errors="raise"
    )
    for column in DATETIME_COLUMNS[1:]:
        if column in prepared:
            prepared[column] = pd.to_datetime(
                prepared[column], utc=True, errors="coerce"
            )

    for column in prepared.columns:
        if column in STRING_COLUMNS:
            prepared[column] = prepared[column].fillna("").astype(str)
        elif column.endswith("_is_stale") or column.endswith("_was_imputed"):
            prepared[column] = prepared[column].fillna(False).astype(bool)
        elif column not in DATETIME_COLUMNS:
            prepared[column] = pd.to_numeric(
                prepared[column], errors="coerce"
            ).astype("float64")
    return prepared


def write_feature_groups(
    observations: pd.DataFrame,
    features: pd.DataFrame,
    project_name: str,
    api_key: str,
) -> None:
    import hopsworks

    project = hopsworks.login(
        project=project_name,
        api_key_value=api_key,
        engine="python",
    )
    try:
        feature_store = project.get_feature_store()
        groups: tuple[tuple[str, str, pd.DataFrame], ...] = (
            (
                "weather_observations",
                "Raw weather and air-quality observations.",
                observations,
            ),
            (
                "weather_features",
                "Time-aligned and engineered weather features.",
                features,
            ),
        )
        for name, description, frame in groups:
            feature_group: Any = feature_store.get_or_create_feature_group(
                name=name,
                version=1,
                description=description,
                primary_key=["city"],
                event_time="timestamp_utc",
                online_enabled=False,
                time_travel_format="HUDI",
                stream=True,
            )
            feature_group.insert(
                _prepare_feature_frame(frame),
                operation="upsert",
                write_options={"wait_for_job": False},
            )
    finally:
        hopsworks.logout()