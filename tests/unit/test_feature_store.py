import sys
from unittest.mock import Mock, patch

import pandas as pd

from weather_forecast_agent.pipeline.feature_store import write_feature_groups


def test_write_feature_groups_upserts_normalized_rows() -> None:
    hopsworks = Mock()
    project = Mock()
    feature_store = Mock()
    feature_group = Mock()
    hopsworks.login.return_value = project
    project.get_feature_store.return_value = feature_store
    feature_store.get_or_create_feature_group.return_value = feature_group

    observations = pd.DataFrame(
        [
            {
                "timestamp_utc": "2026-12-15T18:00:00+00:00",
                "city": "Karachi",
                "aqi": None,
                "aqi_is_stale": False,
                "aqi_status": "fresh",
            }
        ]
    )
    features = pd.DataFrame(
        [
            {
                "timestamp_utc": "2026-12-15T18:00:00+00:00",
                "city": "Karachi",
                "aqi": 101,
                "aqi_was_imputed": False,
                "aqi_rolling_3h": None,
            }
        ]
    )

    with patch.dict(sys.modules, {"hopsworks": hopsworks}):
        write_feature_groups(observations, features, "weather-project", "test-key")

    hopsworks.login.assert_called_once_with(
        project="weather-project",
        api_key_value="test-key",
        engine="python",
    )
    assert feature_store.get_or_create_feature_group.call_count == 2
    assert feature_group.insert.call_count == 2
    for call in feature_store.get_or_create_feature_group.call_args_list:
        assert call.kwargs["time_travel_format"] == "HUDI"
        assert call.kwargs["stream"] is True
    raw_row = feature_group.insert.call_args_list[0].args[0]
    feature_row = feature_group.insert.call_args_list[1].args[0]
    assert str(raw_row["timestamp_utc"].dtype) == "datetime64[ns, UTC]"
    assert raw_row["aqi"].dtype == "float64"
    assert feature_row["aqi_was_imputed"].dtype == bool
    for call in feature_group.insert.call_args_list:
        assert call.kwargs["operation"] == "upsert"
        assert call.kwargs["write_options"] == {"wait_for_job": False}
    hopsworks.logout.assert_called_once_with()
