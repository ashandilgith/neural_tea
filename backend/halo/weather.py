"""Outdoor weather from Open-Meteo (free, no API key): history for training, forecast for tomorrow."""
from __future__ import annotations

from datetime import date, timedelta

import httpx

from .db import DB

FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
GEOCODE = "https://geocoding-api.open-meteo.com/v1/search"
HOURLY = "pressure_msl,temperature_2m,relative_humidity_2m"


def geocode(city: str, client: httpx.Client | None = None) -> tuple[float, float] | None:
    c = client or httpx.Client(timeout=10)
    try:
        r = c.get(GEOCODE, params={"name": city, "count": 1})
        r.raise_for_status()
        res = r.json().get("results") or []
        return (res[0]["latitude"], res[0]["longitude"]) if res else None
    except httpx.HTTPError:
        return None


def _rows(payload: dict) -> list[tuple]:
    h = payload.get("hourly", {})
    return [(t if len(t) > 16 else t + ":00", p, tc, rh)
            for t, p, tc, rh in zip(h.get("time", []), h.get("pressure_msl", []),
                                    h.get("temperature_2m", []), h.get("relative_humidity_2m", []))]


def fetch_recent(lat: float, lon: float, past_days: int = 7, forecast_days: int = 2,
                 client: httpx.Client | None = None) -> list[tuple]:
    c = client or httpx.Client(timeout=15)
    r = c.get(FORECAST, params={"latitude": lat, "longitude": lon, "hourly": HOURLY, "timezone": "auto",
                                "past_days": past_days, "forecast_days": forecast_days})
    r.raise_for_status()
    return _rows(r.json())


def fetch_history(lat: float, lon: float, start: date, end: date, client: httpx.Client | None = None) -> list[tuple]:
    c = client or httpx.Client(timeout=30)
    r = c.get(ARCHIVE, params={"latitude": lat, "longitude": lon, "hourly": HOURLY, "timezone": "auto",
                               "start_date": start.isoformat(), "end_date": end.isoformat()})
    r.raise_for_status()
    return _rows(r.json())


def refresh_user(db: DB, uid: str, client: httpx.Client | None = None, history_days: int = 0) -> int:
    """Pull recent weather + tomorrow's forecast for the user's location (run hourly or before each forecast)."""
    prof = db.get_user(uid)["profile"]
    lat, lon = prof.get("lat"), prof.get("lon")
    if lat is None or lon is None:
        return 0
    rows = fetch_recent(lat, lon, client=client)
    if history_days:
        end = date.today() - timedelta(days=6)
        rows = fetch_history(lat, lon, end - timedelta(days=history_days), end, client=client) + rows
    db.put_weather(uid, rows)
    return len(rows)
