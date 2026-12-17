import pandas as pd

from weather_forecast_agent.pipeline.features import build_features


def test_build_features_masks_stale_values_and_adds_time_features() -> None:
    observations = pd.DataFrame(
        [
            {
                "timestamp_utc": "2026-12-15T15:00:00+00:00",
                "aqi": 100,
                "temp_c": 21,
                "aqi_is_stale": False,
                "weather_is_stale": False,
            },
            {
                "timestamp_utc": "2026-12-15T16:00:00+00:00",
                "aqi": 150,
                "temp_c": 22,
                "aqi_is_stale": True,
                "weather_is_stale": False,
            },
            {
                "timestamp_utc": "2026-12-15T17:00:00+00:00",
                "aqi": None,
                "temp_c": 23,
                "aqi_is_stale": False,
                "weather_is_stale": False,
            },
            {
                "timestamp_utc": "2026-12-15T20:00:00+00:00",
                "aqi": None,
                "temp_c": 24,
                "aqi_is_stale": False,
                "weather_is_stale": False,
            },
        ]
    )

    result = build_features(observations, "Asia/Karachi")

    assert result.loc[0, "local_hour"] == 20
    assert result.loc[1, "aqi"] == 100
    assert result.loc[1, "aqi_was_imputed"]
    assert result.loc[1, "temp_c"] == 22
    assert result.loc[2, "aqi"] == 100
    assert result.loc[2, "aqi_was_imputed"]
    assert pd.isna(result.loc[3, "aqi"])
    assert not result.loc[3, "aqi_was_imputed"]
    assert "temp_c_rolling_3h" in result.columns