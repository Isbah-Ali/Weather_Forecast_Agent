from datetime import date

import pandas as pd

import scripts.backfill_historical as backfill_historical
from scripts.backfill_historical import (
    _build_historical_observations,
    _date_range,
    _merge_by_timestamp,
)
from weather_forecast_agent.config import Settings
from weather_forecast_agent.pipeline.features import build_features
from weather_forecast_agent.pipeline.feature_store import _prepare_feature_frame
from weather_forecast_agent.pipeline.transform import normalize_snapshot


def _settings() -> Settings:
    return Settings(
        aqicn_token="unused",
        aqicn_station_uid="unused",
        openweather_api_key="unused",
        city_name="Karachi",
        latitude=24.9056,
        longitude=67.0822,
        timezone="Asia/Karachi",
        aqi_max_age_hours=3,
        weather_max_age_hours=2,
        hopsworks_project="weather-project",
        hopsworks_api_key="test-key",
    )


def test_date_range_covers_180_days_through_yesterday() -> None:
    start_date, end_date = _date_range(date(2026, 12, 17))

    assert end_date == date(2026, 12, 16)
    assert (end_date - start_date).days == 179


def test_historical_mapping_matches_snapshot_schema_and_feature_inputs() -> None:
    weather_payload = {
        "hourly": {
            "time": [
                "2026-12-15T00:00",
                "2026-12-15T01:00",
                "2026-12-15T02:00",
            ],
            "temperature_2m": [25.0, 24.0, 23.0],
            "relative_humidity_2m": [60, 62, 65],
            "pressure_msl": [1010, 1011, 1012],
            "precipitation": [0.5, 1.0, 1.5],
            "wind_speed_10m": [2.0, 2.5, 3.0],
            "wind_direction_10m": [90, 100, 110],
        }
    }
    air_quality_payload = {
        "hourly": {
            "time": [
                "2026-12-15T00:00",
                "2026-12-15T01:00",
                "2026-12-15T02:00",
            ],
            "us_aqi": [80, 75, 70],
            "pm2_5": [20.0, 18.0, 16.0],
            "pm10": [30.0, 28.0, 25.0],
            "nitrogen_dioxide": [10.0, 9.0, 8.0],
            "ozone": [15.0, 14.0, 13.0],
            "sulphur_dioxide": [5.0, 4.0, 3.0],
            "carbon_monoxide": [200.0, 190.0, 180.0],
            "uv_index": [1.0, 1.0, 0.5],
        }
    }

    result = _build_historical_observations(
        weather_payload, air_quality_payload, _settings()
    )

    assert result.loc[0, "timestamp_utc"] == "2026-12-15T00:00:00+00:00"
    assert result["city"].eq("Karachi").all()
    assert result["aqi_status"].eq("historical").all()
    assert result["weather_status"].eq("historical").all()
    assert not result["aqi_is_stale"].any()
    assert not result["weather_is_stale"].any()
    assert result.loc[2, "precipitation_3h_mm"] == 3.0
    assert result.loc[0, "wind_speed_mps"] == 2.0
    assert pd.isna(result.loc[0, "rain_probability"])

    expected_columns = set(
        normalize_snapshot(
            None,
            None,
            _settings(),
            now=pd.Timestamp("2026-12-15T00:00:00Z").to_pydatetime(),
        )
    )
    assert set(result.columns) == expected_columns

    prepared_observations = _prepare_feature_frame(result)
    prepared_features = _prepare_feature_frame(
        build_features(result, _settings().timezone)
    )
    assert str(prepared_observations["timestamp_utc"].dtype) == "datetime64[ns, UTC]"
    assert prepared_observations["aqi"].dtype == "float64"
    assert prepared_observations["aqi_is_stale"].dtype == bool
    assert prepared_observations["aqi_status"].dtype == object
    assert str(prepared_features["timestamp_utc"].dtype) == "datetime64[ns, UTC]"
    assert prepared_features["aqi_was_imputed"].dtype == bool
    assert prepared_features["aqi_rolling_3h"].dtype == "float64"


def test_missing_hourly_fields_are_null_and_report_unavailable() -> None:
    weather_payload = {"hourly": {"time": ["2026-12-15T00:00"]}}
    air_quality_payload = {"hourly": {"time": ["2026-12-15T00:00"]}}

    result = _build_historical_observations(
        weather_payload, air_quality_payload, _settings()
    )

    assert result.loc[0, "aqi_status"] == "unavailable"
    assert result.loc[0, "weather_status"] == "unavailable"
    assert result.loc[0, "aqi_is_stale"]
    assert result.loc[0, "weather_is_stale"]
    assert pd.isna(result.loc[0, "aqi"])
    assert pd.isna(result.loc[0, "temp_c"])


def test_merge_keeps_existing_timestamp_row_and_sorts() -> None:
    historical = pd.DataFrame(
        [
            {"timestamp_utc": "2026-12-15T01:00:00Z", "aqi": 50},
            {"timestamp_utc": "2026-12-15T00:00:00Z", "aqi": 60},
        ]
    )
    existing = pd.DataFrame(
        [{"timestamp_utc": "2026-12-15T01:00:00Z", "aqi": 45}]
    )

    result = _merge_by_timestamp(historical, existing)

    assert result["timestamp_utc"].is_monotonic_increasing
    assert len(result) == 2
    assert result.loc[1, "aqi"] == 45


def test_run_backfill_saves_and_uploads_merged_frames(
    tmp_path, monkeypatch
) -> None:
    payloads = {
        backfill_historical.WEATHER_API_URL: {
            "hourly": {
                "time": ["2026-12-15T00:00"],
                "temperature_2m": [25.0],
                "relative_humidity_2m": [60],
                "pressure_msl": [1010],
                "precipitation": [0.5],
                "wind_speed_10m": [2.0],
                "wind_direction_10m": [90],
            }
        },
        backfill_historical.AIR_QUALITY_API_URL: {
            "hourly": {
                "time": ["2026-12-15T00:00"],
                "us_aqi": [80],
                "pm2_5": [20.0],
                "pm10": [30.0],
                "nitrogen_dioxide": [10.0],
                "ozone": [15.0],
                "sulphur_dioxide": [5.0],
                "carbon_monoxide": [200.0],
                "uv_index": [1.0],
            }
        },
    }
    calls = []
    uploads = {}

    def fake_get_json(url, params):
        calls.append((url, params))
        return payloads[url]

    def fake_write_feature_groups(**kwargs):
        uploads.update(kwargs)

    monkeypatch.setattr(backfill_historical, "_get_json", fake_get_json)
    monkeypatch.setattr(
        backfill_historical, "write_feature_groups", fake_write_feature_groups
    )

    observations, features = backfill_historical.run_backfill(
        settings=_settings(),
        data_dir=tmp_path,
        today_utc=date(2026, 12, 17),
    )

    assert len(calls) == 2
    assert all(call[1]["start_date"] == "2026-06-20" for call in calls)
    assert all(call[1]["end_date"] == "2026-12-16" for call in calls)
    assert (tmp_path / "raw" / "observations.csv").exists()
    assert (tmp_path / "processed" / "features.csv").exists()
    assert len(uploads["observations"]) == len(observations)
    assert len(uploads["features"]) == len(features)
