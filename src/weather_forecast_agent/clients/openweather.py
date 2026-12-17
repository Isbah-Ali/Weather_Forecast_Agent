from typing import Any

import requests


API_URL = "https://api.openweathermap.org/data/2.5/weather"
TIMEOUT_SECONDS = 20


def fetch_current_weather(
    latitude: float,
    longitude: float,
    api_key: str,
) -> dict[str, Any]:
    try:
        response = requests.get(
            API_URL,
            params={
                "lat": latitude,
                "lon": longitude,
                "appid": api_key,
                "units": "metric",
            },
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        raise RuntimeError(
            "OpenWeather request failed; check the network and API key."
        ) from None

    if response.status_code != 200:
        try:
            error_payload = response.json()
        except ValueError:
            error_payload = {}
        message = (
            error_payload.get("message")
            if isinstance(error_payload, dict)
            else None
        )
        detail = f": {message}" if isinstance(message, str) and message else ""
        raise RuntimeError(
            f"OpenWeather returned HTTP {response.status_code}{detail}."
        )

    try:
        payload = response.json()
    except ValueError:
        raise RuntimeError("OpenWeather returned invalid JSON.") from None

    if not isinstance(payload, dict) or payload.get("cod") != 200:
        raise RuntimeError("OpenWeather response did not contain current weather.")
    if not isinstance(payload.get("main"), dict):
        raise RuntimeError("OpenWeather response is missing its main weather data.")

    return payload