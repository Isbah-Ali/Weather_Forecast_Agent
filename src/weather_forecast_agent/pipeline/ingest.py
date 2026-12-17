from pathlib import Path
from typing import Any

import pandas as pd

from weather_forecast_agent.clients.aqicn import fetch_aqicn
from weather_forecast_agent.clients.openweather import fetch_current_weather
from weather_forecast_agent.config import PROJECT_ROOT, Settings
from weather_forecast_agent.pipeline.features import build_features
from weather_forecast_agent.pipeline.feature_store import write_feature_groups
from weather_forecast_agent.pipeline.transform import normalize_snapshot


def _append_snapshot(path: Path, snapshot: dict[str, Any]) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([snapshot])
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row
    combined = (
        combined.drop_duplicates("timestamp_utc", keep="last")
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    combined.to_csv(path, index=False)
    return combined


def run_ingestion(
    settings: Settings | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    settings = settings or Settings.from_env()
    data_dir = data_dir or PROJECT_ROOT / "data"
    source_errors: dict[str, str] = {}
    aqicn_payload = None
    weather_payload = None

    try:
        aqicn_payload = fetch_aqicn(settings.aqicn_station_uid, settings.aqicn_token)
    except RuntimeError as error:
        source_errors["AQICN"] = str(error)

    try:
        weather_payload = fetch_current_weather(
            settings.latitude, settings.longitude, settings.openweather_api_key
        )
    except RuntimeError as error:
        source_errors["OpenWeather"] = str(error)

    if aqicn_payload is None and weather_payload is None:
        details = "; ".join(source_errors.values())
        raise RuntimeError(f"Both data sources failed. {details}")

    snapshot = normalize_snapshot(
        aqicn_payload,
        weather_payload,
        settings,
        source_errors=source_errors,
    )
    raw_path = data_dir / "raw" / "observations.csv"
    feature_path = data_dir / "processed" / "features.csv"
    history = _append_snapshot(raw_path, snapshot)
    features = build_features(history, settings.timezone)
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(feature_path, index=False)

    if settings.hopsworks_project and settings.hopsworks_api_key:
        write_feature_groups(
            observations=pd.DataFrame([snapshot]),
            features=features.tail(1),
            project_name=settings.hopsworks_project,
            api_key=settings.hopsworks_api_key,
        )
        print("Hopsworks: observations and features upserted.")
    elif settings.hopsworks_project or settings.hopsworks_api_key:
        raise ValueError(
            "Set both HOPSWORKS_PROJECT and HOPSWORKS_API_KEY, or leave both empty."
        )
    else:
        print(
            "Hopsworks upload skipped; configure HOPSWORKS_PROJECT and "
            "HOPSWORKS_API_KEY to persist data remotely."
        )

    for source, error in source_errors.items():
        print(f"{source} unavailable: {error}")
    print(f"Saved snapshot for {snapshot['timestamp_utc']}")
    print(f"AQI status: {snapshot['aqi_status']}; weather status: {snapshot['weather_status']}")
    print(f"Features: {feature_path}")
    return snapshot