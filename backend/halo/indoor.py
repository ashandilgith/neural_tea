"""Indoor climate readings (smart thermostat, Home Assistant, a Bluetooth sensor bridged by the phone).

Compared with outdoor weather, these tell us when someone sat in cold air-conditioning on a hot day.
Without a sensor, the person's own answer ("I was in the office AC all day") is used instead.
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable

from .db import DB


def ingest(db: DB, uid: str, readings: Iterable[dict], source: str = "sensor") -> int:
    rows = []
    for r in readings:
        try:
            ts = datetime.fromisoformat(str(r["ts"]).replace("Z", "+00:00"))
            t = float(r["temp_c"])
        except (KeyError, TypeError, ValueError):
            continue
        if not -10 <= t <= 45:
            continue
        hum = r.get("humidity")
        hum = float(hum) if isinstance(hum, (int, float)) and 0 <= hum <= 100 else None
        rows.append((ts.replace(tzinfo=None).isoformat(timespec="seconds"), t, hum, str(r.get("source", source))[:30]))
    db.put_indoor(uid, rows)
    if rows:
        db.update_profile(uid, {"has_indoor_sensor": True})
    return len(rows)
