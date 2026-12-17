from unittest.mock import Mock, patch

from weather_forecast_agent.clients.aqicn import fetch_aqicn


@patch("weather_forecast_agent.clients.aqicn.requests.get")
def test_fetch_aqicn_uses_station_feed_and_checks_status(mock_get: Mock) -> None:
    response = Mock(status_code=200)
    response.json.return_value = {"status": "ok", "data": {"aqi": 42}}
    mock_get.return_value = response

    result = fetch_aqicn("@1234", "test-token")

    assert result["data"]["aqi"] == 42
    args, kwargs = mock_get.call_args
    assert args[0].endswith("/feed/@1234/")
    assert kwargs["params"] == {"token": "test-token"}
    assert kwargs["timeout"] > 0