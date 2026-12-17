from typing import Any

import requests


API_URL = "https://api.waqi.info/feed/@{station_uid}/"
TIMEOUT_SECONDS = 20


def fetch_aqicn(station_uid: str, token: str) -> dict[str, Any]:
    try:
        response = requests.get(
            API_URL.format(station_uid=station_uid.lstrip("@")),
            params={"token": token},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        raise RuntimeError("AQICN request failed; check the network and token.") from None

    if response.status_code != 200:
        raise RuntimeError(f"AQICN returned HTTP {response.status_code}.")

    try:
        payload = response.json()
    except ValueError:
        raise RuntimeError("AQICN returned invalid JSON.") from None

    if not isinstance(payload, dict):
        raise RuntimeError("AQICN response is not a JSON object.")
    if payload.get("status") != "ok":
        raise RuntimeError(f"AQICN API error: {payload.get('data', 'unknown error')}")
    if not isinstance(payload.get("data"), dict):
        raise RuntimeError("AQICN response is missing its data object.")

    return payload