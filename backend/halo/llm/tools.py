"""Tools the cloud model can call, and the code that runs them against the database.

Every input is validated here: the model's output is treated as untrusted.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Callable

from ..db import DB

MED_TYPES = ["triptan", "gepant", "nsaid", "paracetamol", "combo", "opioid", "ergot", "other"]
PRODROME = ["yawning", "cravings", "neck", "tired", "light", "focus"]
MEAL_FLAGS = ["aged_cheese", "processed_meat", "chocolate", "msg_likely", "citrus", "artificial_sweetener",
              "alcohol", "caffeine", "high_sugar", "fermented"]
DATE = {"type": "string", "description": "YYYY-MM-DD"}

ONBOARDING_TOOLS = [
    {"name": "save_profile", "description": "Save onboarding answers. Include only fields you learned. Use \"skip\" if they decline.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string"}, "age": {"type": ["integer", "string"]}, "sex": {"type": "string"},
         "city": {"type": "string"}, "has_cycle": {"type": ["boolean", "string"]},
         "cycle_len": {"type": ["integer", "string"]}, "last_period_start": {"type": "string"},
         "typical_sleep_hrs": {"type": ["number", "string"]}, "typical_bedtime": {"type": "string"},
         "typical_caffeine_cups": {"type": ["number", "string"]}, "alcohol_per_week": {"type": ["number", "string"]},
         "works_in_ac": {"type": ["boolean", "string"]}, "has_indoor_sensor": {"type": ["boolean", "string"]},
         "migraine_days_per_month": {"type": ["number", "string"]}, "aura": {"type": ["boolean", "string"]},
         "on_preventive": {"type": ["boolean", "string"]}, "preventive_name": {"type": "string"},
         "acute_meds": {"type": "array", "items": {"type": "string"}},
         "self_reported_triggers": {"type": "array", "items": {"type": "object", "properties": {
             "trigger": {"type": "string"}, "confidence": {"type": "number"}}, "required": ["trigger"]}},
         "known_warning_signs": {"type": "array", "items": {"type": "string"}}}}},
    {"name": "finish_onboarding", "description": "Call when every needed field is filled or skipped.",
     "input_schema": {"type": "object", "properties": {}}},
]

DAILY_TOOLS = [
    {"name": "log_day", "description": "Log facts about one day. Only include what the person said.",
     "input_schema": {"type": "object", "required": ["date"], "properties": {
         "date": DATE, "sleep_hrs": {"type": "number"}, "sleep_q": {"type": "integer", "description": "1-5"},
         "stress": {"type": "integer", "description": "0 calm .. 3 very stressed"},
         "caffeine": {"type": "number", "description": "cups"}, "alcohol": {"type": "number", "description": "drinks"},
         "exercise": {"type": "boolean"}, "screen_hrs": {"type": "number"}, "in_ac": {"type": "boolean"},
         "skipped_meal": {"type": "boolean"}, "period": {"type": "boolean"}, "period_started": {"type": "boolean"},
         "prodrome": {"type": "array", "items": {"type": "string", "enum": PRODROME}},
         "migraine_free": {"type": "boolean"}, "note": {"type": "string"}}}},
    {"name": "log_attack", "description": "Log a migraine (now or in the past).",
     "input_schema": {"type": "object", "required": ["onset_date"], "properties": {
         "onset_date": DATE, "onset_time": {"type": "string", "description": "HH:MM"}, "end_date": DATE,
         "severity": {"type": "integer", "description": "1 mild, 2 moderate, 3 severe"}, "aura": {"type": "boolean"},
         "relief": {"type": "integer", "description": "0 none .. 3 gone"},
         "meds": {"type": "array", "items": {"type": "object", "required": ["name"], "properties": {
             "name": {"type": "string"}, "type": {"type": "string", "enum": MED_TYPES}, "time": {"type": "string"}}}}}}},
    {"name": "log_meal", "description": "Log a meal or drink the person described.",
     "input_schema": {"type": "object", "required": ["date", "description"], "properties": {
         "date": DATE, "time": {"type": "string", "description": "HH:MM"}, "description": {"type": "string"},
         "flags": {"type": "object", "properties": {k: {"type": "boolean"} for k in MEAL_FLAGS}}}}},
    {"name": "get_forecast", "description": "Get tomorrow's migraine outlook for this person.",
     "input_schema": {"type": "object", "properties": {}}},
]


class ToolError(ValueError):
    pass


def _date(s: Any, today: date, max_back: int = 30) -> str:
    try:
        d = date.fromisoformat(str(s)[:10])
    except ValueError:
        raise ToolError(f"bad date {s!r}")
    if d > today or (today - d).days > max_back:
        raise ToolError(f"date {d} out of range")
    return d.isoformat()


def _num(v: Any, lo: float, hi: float) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return min(max(x, lo), hi)


def _bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        if v.lower() in ("yes", "true", "y"):
            return True
        if v.lower() in ("no", "false", "n"):
            return False
    return None


def _time(v: Any) -> str | None:
    m = re.match(r"^(\d{1,2}):(\d{2})", str(v or ""))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return f"{int(m.group(1)):02d}:{m.group(2)}"


class ToolRunner:
    """Executes tool calls for one user. `saved` collects short labels for the app to show as chips."""

    def __init__(self, db: DB, uid: str, today: date, forecast_fn: Callable[[], dict] | None = None,
                 geocode_fn: Callable[[str], tuple[float, float] | None] | None = None):
        self.db, self.uid, self.today = db, uid, today
        self.forecast_fn, self.geocode_fn = forecast_fn, geocode_fn
        self.saved: list[str] = []
        self.finished = False

    def run(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return {"ok": False, "error": f"unknown tool {name}"}
        try:
            return {"ok": True, **(fn(args or {}) or {})}
        except ToolError as e:
            return {"ok": False, "error": str(e)}

    # ---- onboarding ----
    def t_save_profile(self, a: dict) -> dict:
        clean: dict[str, Any] = {}
        for k, v in a.items():
            if v == "skip" or v is None:
                clean[k] = "skip"; continue
            if k in ("has_cycle", "works_in_ac", "has_indoor_sensor", "aura", "on_preventive"):
                b = _bool(v); clean[k] = b if b is not None else "skip"
            elif k in ("cycle_len",):
                n = _num(v, 18, 60); clean[k] = int(n) if n else "skip"
            elif k in ("typical_sleep_hrs",):
                clean[k] = _num(v, 2, 14) or "skip"
            elif k in ("typical_caffeine_cups", "alcohol_per_week", "migraine_days_per_month", "age"):
                n = _num(v, 0, 120); clean[k] = n if n is not None else "skip"
            elif k == "last_period_start":
                try:
                    clean[k] = _date(v, self.today, max_back=120)
                except ToolError:
                    clean[k] = "skip"
            elif k == "self_reported_triggers" and isinstance(v, list):
                clean[k] = [{"trigger": str(t.get("trigger", ""))[:60],
                             "confidence": _num(t.get("confidence", 0.7), 0, 1)} for t in v if isinstance(t, dict)]
            elif k in ("acute_meds", "known_warning_signs") and isinstance(v, list):
                clean[k] = [str(x)[:60] for x in v][:10]
            elif isinstance(v, str):
                clean[k] = v[:80]
        if clean.get("has_cycle") is False:
            clean.setdefault("cycle_len", "skip"); clean.setdefault("last_period_start", "skip")
        if isinstance(clean.get("city"), str) and clean["city"] != "skip" and self.geocode_fn:
            loc = self.geocode_fn(clean["city"])
            if loc:
                clean["lat"], clean["lon"] = loc
        prof = self.db.update_profile(self.uid, clean)
        self.saved += [k for k in clean]
        from .prompts import ONBOARDING_SLOTS
        missing = [k for k, _, req, _ in ONBOARDING_SLOTS if req and prof.get(k) in (None, "", [])]
        return {"still_needed": missing}

    def t_finish_onboarding(self, a: dict) -> dict:
        from .prompts import ONBOARDING_SLOTS
        prof = self.db.get_user(self.uid)["profile"]
        missing = [k for k, _, req, _ in ONBOARDING_SLOTS if req and prof.get(k) in (None, "", [])]
        if missing:
            raise ToolError(f"still needed: {missing}. Ask, or save 'skip' if they decline.")
        self.db.update_profile(self.uid, {}, done=True)
        self.finished = True
        return {}

    # ---- daily ----
    def t_log_day(self, a: dict) -> dict:
        d = _date(a.get("date"), self.today)
        f: dict[str, Any] = {}
        for k, lo, hi in (("sleep_hrs", 0, 16), ("sleep_q", 1, 5), ("stress", 0, 3), ("caffeine", 0, 20),
                          ("alcohol", 0, 30), ("screen_hrs", 0, 24)):
            if k in a and _num(a[k], lo, hi) is not None:
                f[k] = _num(a[k], lo, hi)
        for k in ("exercise", "in_ac", "skipped_meal", "period"):
            if _bool(a.get(k)) is not None:
                f[k] = _bool(a.get(k))
        if isinstance(a.get("prodrome"), list):
            f["prodrome"] = [p for p in a["prodrome"] if p in PRODROME]
        if a.get("note"):
            f["note"] = str(a["note"])[:300]
        if a.get("period_started"):
            f["period"] = True
            self.db.update_profile(self.uid, {"last_period_start": d})
        no_attack = 1 if a.get("migraine_free") is True else None
        status = "logged" if d == self.today.isoformat() else "backfilled"
        self.db.upsert_day(self.uid, d, f, status=status, no_attack=no_attack)
        self.saved += [f"{k}" for k in f] + (["migraine-free"] if no_attack else [])
        return {"date": d, "saved": list(f) + (["migraine_free"] if no_attack else [])}

    def t_log_attack(self, a: dict) -> dict:
        d = _date(a.get("onset_date"), self.today)
        meds = []
        for m in a.get("meds") or []:
            if isinstance(m, dict) and m.get("name"):
                meds.append({"name": str(m["name"])[:40], "type": m.get("type") if m.get("type") in MED_TYPES else "other",
                             "time": _time(m.get("time"))})
        sev = _num(a.get("severity"), 1, 3)
        rel = _num(a.get("relief"), 0, 3)
        end = None
        if a.get("end_date"):
            try:
                end = _date(a["end_date"], self.today)
            except ToolError:
                end = None
        aid = self.db.add_attack(self.uid, d, onset_time=_time(a.get("onset_time")),
                                 severity=None if sev is None else int(sev), aura=_bool(a.get("aura")),
                                 relief=None if rel is None else int(rel), meds=meds, end_date=end,
                                 source="live" if d == self.today.isoformat() else "backfill")
        self.saved.append("migraine")
        return {"attack_id": aid, "date": d}

    def t_log_meal(self, a: dict) -> dict:
        d = _date(a.get("date"), self.today)
        flags = {k: bool(v) for k, v in (a.get("flags") or {}).items() if k in MEAL_FLAGS}
        mid = self.db.add_meal(self.uid, d, _time(a.get("time")), "voice", str(a.get("description", ""))[:200],
                               {"flags": flags})
        self.saved.append("meal")
        return {"meal_id": mid}

    def t_get_forecast(self, a: dict) -> dict:
        if not self.forecast_fn:
            return {"available": False}
        f = self.forecast_fn()
        return {"level": f["level"], "chance": f["p"], "because": [r["label"] for r in f["reasons"]],
                "helping": f["helping"]}


def unknown_days(db: DB, uid: str, today: date, lookback: int = 7) -> list[str]:
    """Recent days where we don't know if there was a migraine (no attack record, not confirmed free)."""
    att = {a["onset_date"] for a in db.attacks(uid)}
    out = []
    created = date.fromisoformat(db.get_user(uid)["created_at"][:10])
    for k in range(1, lookback + 1):
        d = today - timedelta(days=k)
        if d < created:
            break
        ds = d.isoformat()
        rec = db.get_day(uid, ds)
        if ds not in att and not (rec and (rec.get("no_attack") == 1 or rec.get("status") == "logged")):
            out.append(ds)
    return out
