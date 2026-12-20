from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from weather_forecast_agent.config import PROJECT_ROOT, Settings
from weather_forecast_agent.pipeline.features import build_features
from weather_forecast_agent.pipeline.feature_store import write_feature_groups
from weather_forecast_agent.pipeline.transform import normalize_snapshot


WEATHER_API_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
REQUEST_TIMEOUT_SECONDS = 60
BACKFILL_DAYS = 180

WEATHER_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
)
AIR_QUALITY_VARIABLES = (
    "us_aqi",
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "ozone",
    "sulphur_dioxide",
    "carbon_monoxide",
    "uv_index",
)


def _date_range(today_utc: date) -> tuple[date, date]:
    end_date = today_utc - timedelta(days=1)
    start_date = end_date - timedelta(days=BACKFILL_DAYS - 1)
    return start_date, end_date


def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object from {url}.")
    return payload


def _hourly_frame(
    payload: dict[str, Any], variables: tuple[str, ...], source_name: str
) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        raise ValueError(f"{source_name} response does not contain hourly timestamps.")

    timestamps = pd.to_datetime(hourly["time"], utc=True, errors="raise")
    frame = pd.DataFrame({"timestamp_utc": timestamps})
    for variable in variables:
        values = hourly.get(variable)
        if values is None:
            values = [None] * len(timestamps)
        if not isinstance(values, list) or len(values) != len(timestamps):
            raise ValueError(
                f"{source_name} returned invalid hourly values for {variable}."
            )
        frame[variable] = pd.to_numeric(
            pd.Series(values, index=frame.index), errors="coerce"
        )

    return (
        frame.drop_duplicates("timestamp_utc", keep="last")
        .set_index("timestamp_utc")
        .sort_index()
    )


def _value(values: pd.Series, name: str) -> float | None:
    value = values.get(name)
    return None if pd.isna(value) else float(value)


def _build_historical_observations(
    weather_payload: dict[str, Any],
    air_quality_payload: dict[str, Any],
    settings: Settings,
) -> pd.DataFrame:
    weather = _hourly_frame(weather_payload, WEATHER_VARIABLES, "Historical Weather API")
    air_quality = _hourly_frame(
        air_quality_payload, AIR_QUALITY_VARIABLES, "Air Quality API"
    )
    timestamps = weather.index.union(air_quality.index).sort_values()
    if timestamps.empty:
        raise ValueError("The Open-Meteo APIs returned no historical hourly data.")

    combined = pd.concat(
        [weather.reindex(timestamps), air_quality.reindex(timestamps)], axis=1
    )
    precipitation_3h = combined["precipitation"].rolling("3h", min_periods=3).sum()
    rows: list[dict[str, Any]] = []

    for timestamp, values in combined.iterrows():
        has_air_quality = any(
            pd.notna(values.get(column))
            for column in (
                "us_aqi",
                "pm2_5",
                "pm10",
                "nitrogen_dioxide",
                "ozone",
                "sulphur_dioxide",
                "carbon_monoxide",
            )
        )
        has_weather = any(
            pd.notna(values.get(column))
            for column in (
                "temperature_2m",
                "relative_humidity_2m",
                "pressure_msl",
                "precipitation",
                "wind_speed_10m",
                "wind_direction_10m",
            )
        )
        observed_at = timestamp.isoformat()
        row = normalize_snapshot(
            None,
            None,
            settings,
            now=timestamp.to_pydatetime(),
        )
        row.update(
            {
                "aqi_observed_at_utc": observed_at if has_air_quality else None,
                "weather_observed_at_utc": observed_at if has_weather else None,
                "aqi_status": "historical" if has_air_quality else "unavailable",
                "weather_status": "historical" if has_weather else "unavailable",
                "aqi": _value(values, "us_aqi"),
                "pm25": _value(values, "pm2_5"),
                "pm10": _value(values, "pm10"),
                "no2": _value(values, "nitrogen_dioxide"),
                "o3": _value(values, "ozone"),
                "so2": _value(values, "sulphur_dioxide"),
                "co": _value(values, "carbon_monoxide"),
                "temp_c": _value(values, "temperature_2m"),
                "humidity_pct": _value(values, "relative_humidity_2m"),
                "pressure_hpa": _value(values, "pressure_msl"),
                "precipitation_1h_mm": _value(values, "precipitation"),
                "precipitation_3h_mm": (
                    None
                    if pd.isna(precipitation_3h.loc[timestamp])
                    else float(precipitation_3h.loc[timestamp])
                ),
                "uv_index": _value(values, "uv_index"),
                "wind_speed_mps": _value(values, "wind_speed_10m"),
                "wind_direction_deg": _value(values, "wind_direction_10m"),
                "aqi_is_stale": not has_air_quality,
                "weather_is_stale": not has_weather,
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def _merge_by_timestamp(
    historical: pd.DataFrame, existing: pd.DataFrame | None = None
) -> pd.DataFrame:
    frames = [historical]
    if existing is not None and not existing.empty:
        frames.append(existing)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["timestamp_utc"] = pd.to_datetime(
        combined["timestamp_utc"], utc=True, errors="raise"
    )
    return (
        combined.drop_duplicates("timestamp_utc", keep="last")
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )


def _read_existing(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def run_backfill(
    settings: Settings | None = None,
    data_dir: Path | None = None,
    today_utc: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings = settings or Settings.from_env()
    if not settings.hopsworks_project or not settings.hopsworks_api_key:
        raise ValueError(
            "Historical backfill uploads to Hopsworks; set both "
            "HOPSWORKS_PROJECT and HOPSWORKS_API_KEY."
        )

    start_date, end_date = _date_range(today_utc or datetime.now(timezone.utc).date())
    date_params = {
        "latitude": settings.latitude,
        "longitude": settings.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "timezone": "GMT",
    }
    weather_payload = _get_json(
        WEATHER_API_URL,
        {
            **date_params,
            "hourly": ",".join(WEATHER_VARIABLES),
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
        },
    )
    air_quality_payload = _get_json(
        AIR_QUALITY_API_URL,
        {**date_params, "hourly": ",".join(AIR_QUALITY_VARIABLES)},
    )
    historical = _build_historical_observations(
        weather_payload, air_quality_payload, settings
    )
    if historical["weather_status"].eq("unavailable").all():
        raise ValueError("Historical Weather API returned no usable weather values.")
    if historical["aqi_status"].eq("unavailable").all():
        raise ValueError("Air Quality API returned no usable air-quality values.")

    data_dir = data_dir or PROJECT_ROOT / "data"
    raw_path = data_dir / "raw" / "observations.csv"
    features_path = data_dir / "processed" / "features.csv"
    observations = _merge_by_timestamp(historical, _read_existing(raw_path))
    features = build_features(observations, settings.timezone)

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    features_path.parent.mkdir(parents=True, exist_ok=True)
    observations.to_csv(raw_path, index=False)
    features.to_csv(features_path, index=False)
    write_feature_groups(
        observations=observations,
        features=features,
        project_name=settings.hopsworks_project,
        api_key=settings.hopsworks_api_key,
    )

    print(
        f"Backfilled {len(historical)} historical timestamps "
        f"from {start_date} through {end_date}."
    )
    print(
        f"Saved {len(observations)} observations and {len(features)} feature rows; "
        f"uploaded both feature groups to Hopsworks."
    )
    print(f"Observations: {raw_path}")
    print(f"Features: {features_path}")
    return observations, features


if __name__ == "__main__":
    run_backfill()
