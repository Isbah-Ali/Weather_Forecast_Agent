import math
from zoneinfo import ZoneInfo

import pandas as pd


OBSERVED_METRICS = (
    "aqi",
    "pm25",
    "pm10",
    "temp_c",
    "humidity_pct",
    "pressure_hpa",
    "precipitation_1h_mm",
    "wind_speed_mps",
)
IMPUTATION_MAX_AGE = pd.Timedelta("2h")


def _forward_fill_recent(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    filled = series.copy()
    was_imputed = pd.Series(False, index=series.index)
    last_value = None
    last_valid_time = None

    for timestamp, value in series.items():
        if pd.notna(value):
            last_value = value
            last_valid_time = timestamp
        elif (
            last_valid_time is not None
            and timestamp - last_valid_time <= IMPUTATION_MAX_AGE
        ):
            filled.at[timestamp] = last_value
            was_imputed.at[timestamp] = True

    return filled, was_imputed


def build_features(observations: pd.DataFrame, timezone_name: str) -> pd.DataFrame:
    if observations.empty:
        return observations.copy()
    if "timestamp_utc" not in observations:
        raise ValueError("Observations must include timestamp_utc.")

    frame = observations.copy()
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    frame = (
        frame.sort_values("timestamp_utc")
        .drop_duplicates("timestamp_utc", keep="last")
        .set_index("timestamp_utc")
    )

    for metric in OBSERVED_METRICS:
        if metric not in frame:
            frame[metric] = float("nan")
    if "aqi_is_stale" in frame:
        frame.loc[frame["aqi_is_stale"].fillna(True), ["aqi", "pm25", "pm10"]] = float(
            "nan"
        )
    if "weather_is_stale" in frame:
        weather_metrics = [
            "temp_c",
            "humidity_pct",
            "pressure_hpa",
            "precipitation_1h_mm",
            "wind_speed_mps",
        ]
        frame.loc[
            frame["weather_is_stale"].fillna(True), weather_metrics
        ] = float("nan")

    local_time = frame.index.tz_convert(ZoneInfo(timezone_name))
    frame["local_hour"] = local_time.hour
    frame["day_of_week"] = local_time.day_of_week
    frame["month"] = local_time.month
    hour_phase = 2 * math.pi * frame["local_hour"] / 24
    frame["hour_sin"] = hour_phase.map(math.sin)
    frame["hour_cos"] = hour_phase.map(math.cos)

    elapsed_hours = frame.index.to_series().diff().dt.total_seconds() / 3600
    for metric in OBSERVED_METRICS:
        frame[metric], frame[f"{metric}_was_imputed"] = _forward_fill_recent(
            frame[metric]
        )

    for metric in ("aqi", "temp_c", "humidity_pct", "wind_speed_mps"):
        frame[f"{metric}_change_per_hour"] = frame[metric].diff() / elapsed_hours
        series = frame[metric]
        frame[f"{metric}_rolling_3h"] = series.rolling("3h", min_periods=2).mean()
        frame[f"{metric}_rolling_24h"] = series.rolling("24h", min_periods=2).mean()

    return frame.reset_index()