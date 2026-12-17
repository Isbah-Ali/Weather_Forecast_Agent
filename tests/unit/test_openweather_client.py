import pytest
from unittest.mock import Mock, patch

from weather_forecast_agent.clients.openweather import fetch_current_weather


@patch("weather_forecast_agent.clients.openweather.requests.get")
def test_fetch_current_weather_requests_metric_units(mock_get: Mock) -> None:
    response = Mock(status_code=200)
    response.json.return_value = {"cod": 200, "main": {"temp": 20}}
    mock_get.return_value = response

    result = fetch_current_weather(24.9, 67.0, "test-key")

    assert result["main"]["temp"] == 20
    kwargs = mock_get.call_args.kwargs
    assert kwargs["params"]["units"] == "metric"
    assert kwargs["params"]["lat"] == 24.9
    assert kwargs["params"]["lon"] == 67.0


@patch("weather_forecast_agent.clients.openweather.requests.get")
def test_fetch_current_weather_reports_api_authentication_error(
    mock_get: Mock,
) -> None:
    response = Mock(status_code=401)
    response.json.return_value = {"message": "Invalid API key."}
    mock_get.return_value = response

    with pytest.raises(RuntimeError, match="HTTP 401: Invalid API key"):
        fetch_current_weather(24.9, 67.0, "test-key")