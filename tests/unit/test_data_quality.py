from datetime import datetime, timedelta, timezone

from weather_forecast_agent.config import Settings
from weather_forecast_agent.pipeline.quality import is_stale, parse_source_time
from weather_forecast_agent.pipeline.transform import normalize_snapshot


def test_parse_source_time_normalizes_timezone_to_utc() -> None:
    result = parse_source_time("2026-12-15T20:00:00+05:00")

    assert result == datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc)


def test_is_stale_flags_old_and_future_timestamps() -> None:
    now = datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc)

    assert not is_stale(now - timedelta(hours=1), now, timedelta(hours=3))
    assert is_stale(now - timedelta(hours=4), now, timedelta(hours=3))
    assert is_stale(now + timedelta(minutes=1), now, timedelta(hours=3))


def test_normalize_snapshot_keeps_source_times_and_metric_values() -> None:
    settings = Settings(
        aqicn_token="test",
        aqicn_station_uid="1234",
        openweather_api_key="test",
        city_name="Karachi",
        latitude=24.9,
        longitude=67.0,
        timezone="Asia/Karachi",
        aqi_max_age_hours=3,
        weather_max_age_hours=2,
    )
    now = datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc)
    aqicn_payload = {
        "data": {
            "aqi": 80,
            "city": {"name": "Karachi NED"},
            "time": {"iso": "2026-12-15T19:00:00+05:00"},
            "iaqi": {"pm25": {"v": 35}},
        }
    }
    weather_payload = {
        "dt": int(now.timestamp()),
        "main": {"temp": 21.5, "humidity": 60},
        "wind": {"speed": 2.0, "deg": 230},
    }

    result = normalize_snapshot(aqicn_payload, weather_payload, settings, now)

    assert result["aqi_status"] == "fresh"
    assert result["weather_status"] == "fresh"
    assert result["aqi_observed_at_utc"] == "2026-12-15T14:00:00+00:00"
    assert result["temp_c"] == 21.5
    assert result["pm25"] == 35