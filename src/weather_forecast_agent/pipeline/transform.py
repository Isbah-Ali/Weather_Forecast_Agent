from datetime import datetime, timedelta, timezone
from typing import Any

from weather_forecast_agent.config import Settings
from weather_forecast_agent.pipeline.quality import is_stale, parse_source_time


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _aqicn_value(data: dict[str, Any], key: str) -> float | None:
    item = data.get("iaqi", {}).get(key, {})
    return _number(item.get("v")) if isinstance(item, dict) else None


def normalize_snapshot(
    aqicn_payload: dict[str, Any] | None,
    weather_payload: dict[str, Any] | None,
    settings: Settings,
    now: datetime | None = None,
    source_errors: dict[str, str] | None = None,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Snapshot time must be timezone-aware.")
    now = now.astimezone(timezone.utc)
    snapshot_time = now.replace(minute=0, second=0, microsecond=0)

    row: dict[str, Any] = {
        "timestamp_utc": snapshot_time.isoformat(),
        "city": settings.city_name,
        "aqicn_station": None,
        "aqi_observed_at_utc": None,
        "weather_observed_at_utc": None,
        "aqi_status": "unavailable",
        "weather_status": "unavailable",
        "aqi": None,
        "pm25": None,
        "pm10": None,
        "no2": None,
        "o3": None,
        "so2": None,
        "co": None,
        "temp_c": None,
        "humidity_pct": None,
        "pressure_hpa": None,
        "precipitation_1h_mm": None,
        "precipitation_3h_mm": None,
        "rain_probability": None,
        "uv_index": None,
        "wind_speed_mps": None,
        "wind_direction_deg": None,
        "aqi_is_stale": True,
        "weather_is_stale": True,
        "source_errors": "; ".join(
            f"{source}: {message}" for source, message in (source_errors or {}).items()
        ),
    }

    if aqicn_payload is not None:
        data = aqicn_payload["data"]
        source_time_value = data.get("time", {}).get("iso") or data.get("time", {}).get(
            "v"
        )
        if source_time_value is not None:
            observed_at = parse_source_time(source_time_value)
            stale = is_stale(
                observed_at, now, timedelta(hours=settings.aqi_max_age_hours)
            )
            row.update(
                {
                    "aqicn_station": data.get("city", {}).get("name"),
                    "aqi_observed_at_utc": observed_at.isoformat(),
                    "aqi_status": "stale" if stale else "fresh",
                    "aqi_is_stale": stale,
                    "aqi": _number(data.get("aqi")),
                    "pm25": _aqicn_value(data, "pm25"),
                    "pm10": _aqicn_value(data, "pm10"),
                    "no2": _aqicn_value(data, "no2"),
                    "o3": _aqicn_value(data, "o3"),
                    "so2": _aqicn_value(data, "so2"),
                    "co": _aqicn_value(data, "co"),
                }
            )
        else:
            row["aqi_status"] = "missing_timestamp"

    if weather_payload is not None:
        observed_at = parse_source_time(weather_payload["dt"])
        stale = is_stale(
            observed_at, now, timedelta(hours=settings.weather_max_age_hours)
        )
        main = weather_payload.get("main", {})
        wind = weather_payload.get("wind", {})
        rain = weather_payload.get("rain", {})
        row.update(
            {
                "weather_observed_at_utc": observed_at.isoformat(),
                "weather_status": "stale" if stale else "fresh",
                "weather_is_stale": stale,
                "temp_c": _number(main.get("temp")),
                "humidity_pct": _number(main.get("humidity")),
                "pressure_hpa": _number(main.get("pressure")),
                "precipitation_1h_mm": _number(rain.get("1h")),
                "precipitation_3h_mm": _number(rain.get("3h")),
                "wind_speed_mps": _number(wind.get("speed")),
                "wind_direction_deg": _number(wind.get("deg")),
            }
        )

    return row