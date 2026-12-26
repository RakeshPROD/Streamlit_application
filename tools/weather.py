"""Fetch real-time weather data from OpenWeather."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from typing import Any

import requests

from tools.secrets import get_secret


WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"


def get_weather(
    city: str | None = None,
    *,
    lat: float | None = None,
    lon: float | None = None,
    units: str = "metric",
) -> dict[str, Any]:
    """Return normalized real-time weather data for a city or coordinates."""
    api_key = get_secret("OPENWEATHER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENWEATHER_API_KEY is missing. Add OPENWEATHER_API_KEY to .env."
        )

    if city:
        location = {"q": city}
    elif lat is not None and lon is not None:
        location = {"lat": lat, "lon": lon}
    else:
        raise ValueError("Provide either a city or both latitude and longitude.")

    if units not in {"standard", "metric", "imperial"}:
        raise ValueError("units must be 'standard', 'metric', or 'imperial'")

    response = requests.get(
        WEATHER_URL,
        params={"appid": api_key, "units": units, **location},
        timeout=15,
    )
    if response.status_code == 401:
        raise RuntimeError("The OpenWeather API key is invalid or not activated.")
    if response.status_code == 404:
        raise RuntimeError(f"Location not found: {city or f'{lat}, {lon}'}")

    try:
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        raise RuntimeError(f"Weather API request failed: {error}") from error
    except ValueError as error:
        raise RuntimeError("Weather API returned invalid JSON.") from error

    main = data.get("main", {})
    wind = data.get("wind", {})
    weather = data.get("weather", [{}])[0]
    sys = data.get("sys", {})

    return {
        "location": data.get("name", city or ""),
        "country": sys.get("country"),
        "temperature": main.get("temp"),
        "feels_like": main.get("feels_like"),
        "humidity": main.get("humidity"),
        "pressure": main.get("pressure"),
        "wind_speed": wind.get("speed"),
        "weather": weather.get("description"),
        "cloudiness": data.get("clouds", {}).get("all"),
        "sunrise": _format_unix_time(sys.get("sunrise")),
        "sunset": _format_unix_time(sys.get("sunset")),
        "units": units,
    }


def _format_unix_time(value: int | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description="Get real-time weather")
    parser.add_argument("city", nargs="?", help="City name")
    parser.add_argument("--lat", type=float, help="Latitude")
    parser.add_argument("--lon", type=float, help="Longitude")
    parser.add_argument(
        "--units",
        choices=["standard", "metric", "imperial"],
        default="metric",
    )
    args = parser.parse_args()

    weather = get_weather(
        args.city,
        lat=args.lat,
        lon=args.lon,
        units=args.units,
    )
    for key, value in weather.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()