import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    aqicn_token: str
    aqicn_station_uid: str
    openweather_api_key: str
    city_name: str
    latitude: float
    longitude: float
    timezone: str
    aqi_max_age_hours: float
    weather_max_age_hours: float
    hopsworks_project: str | None = None
    hopsworks_api_key: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        aqicn_token = os.getenv("AQICN_TOKEN") or os.getenv("AQICN_API")
        openweather_api_key = os.getenv("OPENWEATHER_API_KEY") or os.getenv(
            "OpenWeather_API"
        )
        aqicn_station_uid = os.getenv("AQICN_STATION_UID")
        hopsworks_project = os.getenv("HOPSWORKS_PROJECT", "").strip() or None
        hopsworks_api_key = os.getenv("HOPSWORKS_API_KEY", "").strip() or None
        missing = [
            name
            for name, value in (
                ("AQICN_TOKEN (or AQICN_API)", aqicn_token),
                ("AQICN_STATION_UID", aqicn_station_uid),
                ("OPENWEATHER_API_KEY (or OpenWeather_API)", openweather_api_key),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                "Missing required environment variables: " + ", ".join(missing)
            )
        if bool(hopsworks_project) != bool(hopsworks_api_key):
            raise ValueError(
                "Set both HOPSWORKS_PROJECT and HOPSWORKS_API_KEY, or leave both empty."
            )

        return cls(
            aqicn_token=aqicn_token or "",
            aqicn_station_uid=(aqicn_station_uid or "").lstrip("@"),
            openweather_api_key=openweather_api_key or "",
            city_name=os.getenv("CITY_NAME", "Karachi"),
            latitude=float(os.getenv("CITY_LAT", "24.9056")),
            longitude=float(os.getenv("CITY_LON", "67.0822")),
            timezone=os.getenv("TIMEZONE", "Asia/Karachi"),
            aqi_max_age_hours=float(os.getenv("AQI_MAX_AGE_HOURS", "3")),
            weather_max_age_hours=float(os.getenv("WEATHER_MAX_AGE_HOURS", "2")),
            hopsworks_project=hopsworks_project,
            hopsworks_api_key=hopsworks_api_key,
        )