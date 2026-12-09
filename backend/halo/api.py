"""HTTP API for the app. Run: uvicorn halo.api:app --reload

Authentication is not included: put this behind your auth (e.g. Supabase/Firebase JWT) and derive
user_id from the token, never from the request body, before going live.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import secrets
import time

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from . import indoor, speech, vision, weather
from .config import settings
from .db import DB
from .llm import get_llm
from .llm.harness import Harness
from .model.forecaster import Forecaster

app = FastAPI(title="Halo API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

db = DB(settings.db_path)
llm = get_llm()
forecaster = Forecaster(db)
harness = Harness(db, llm,
                  forecast_fn=lambda uid: forecaster.forecast(uid, save=False),
                  geocode_fn=weather.geocode,
                  vision_fn=lambda img, mt, taken_at=None: vision.analyze_meal(llm, img, mt, taken_at))

MAX_IMAGE = 8 * 1024 * 1024
MAX_AUDIO = 15 * 1024 * 1024


def _user(uid: str) -> dict:
    u = db.get_user(uid)
    if not u:
        raise HTTPException(404, "unknown user")
    return u


class ChatIn(BaseModel):
    user_id: str
    text: str


class FeedbackIn(BaseModel):
    user_id: str | None = None
    text: str
    rating: int | None = None


class DayIn(BaseModel):
    day: dict[str, Any] = {}
    attack: dict[str, Any] | None = None


class IndoorIn(BaseModel):
    user_id: str
    readings: list[dict[str, Any]]


@app.post("/users")
def create_user() -> dict:
    uid = db.create_user()
    first = harness.handle(uid, "Hi, I just installed the app.")
    return {"user_id": uid, **first}


@app.post("/chat")
def chat(body: ChatIn) -> dict:
    _user(body.user_id)
    return harness.handle(body.user_id, body.text[:2000])


@app.post("/chat/photo")
async def chat_photo(user_id: str = Form(...), text: str = Form(""), photo: UploadFile = File(...)) -> dict:
    _user(user_id)
    img = await photo.read()
    if len(img) > MAX_IMAGE:
        raise HTTPException(413, "photo too large")
    try:
        return harness.handle(user_id, text[:2000], image=img, image_type=photo.content_type or "image/jpeg")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/voice")
async def voice(user_id: str = Form(...), audio: UploadFile = File(...), speak: bool = Form(False)):
    """Server-side speech (only if HALO_STT=openai). Otherwise the client sends text to /chat."""
    _user(user_id)
    data = await audio.read()
    if len(data) > MAX_AUDIO:
        raise HTTPException(413, "audio too long")
    try:
        text = speech.transcribe(data, audio.filename or "audio.webm")
    except speech.SpeechNotConfigured as e:
        raise HTTPException(501, str(e))
    out = harness.handle(user_id, text)
    out["heard"] = text
    if speak:
        try:
            return Response(speech.synthesize(out["reply"]), media_type="audio/mpeg",
                            headers={"X-Halo-Reply": out["reply"][:500].encode("ascii", "ignore").decode()})
        except speech.SpeechNotConfigured:
            pass
    return out


@app.post("/indoor")
def post_indoor(body: IndoorIn) -> dict:
    _user(body.user_id)
    return {"stored": indoor.ingest(db, body.user_id, body.readings)}


@app.post("/weather/refresh/{user_id}")
def refresh_weather(user_id: str, history_days: int = 0) -> dict:
    _user(user_id)
    return {"rows": weather.refresh_user(db, user_id, history_days=min(history_days, 365))}


_weather_at: dict[str, float] = {}


@app.get("/forecast/{user_id}")
def get_forecast(user_id: str, for_date: date | None = None) -> dict:
    _user(user_id)
    if time.time() - _weather_at.get(user_id, 0) > 3600:  # at most hourly per user
        try:
            weather.refresh_user(db, user_id, history_days=0 if user_id in _weather_at else 60)
            _weather_at[user_id] = time.time()
        except Exception:
            pass  # forecast still works without fresh weather
    return forecaster.forecast(user_id, for_date)


@app.get("/triggers/{user_id}")
def get_triggers(user_id: str) -> dict:
    _user(user_id)
    return forecaster.triggers(user_id)


WEB = Path(__file__).resolve().parents[2] / "web" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """The Halo app, told to use this server for chat, storage and forecasts."""
    if not WEB.exists():
        return "<p>Halo API is running. The web app was not found next to the backend.</p>"
    return WEB.read_text(encoding="utf-8").replace("<!--HALO_API-->", "<script>window.HALO_API=''</script>", 1)


DAY_FIELDS = {"sleep_hrs": (0, 16), "sleep_q": (1, 5), "stress": (0, 3), "caffeine": (0, 20), "alcohol": (0, 30),
              "screen_hrs": (0, 24)}
DAY_FLAGS = ("exercise", "skipped_meal", "period", "in_ac")
PRODROME = {"yawning", "cravings", "neck", "tired", "light", "focus"}
MED_TYPES = {"triptan", "gepant", "nsaid", "paracetamol", "combo", "opioid", "ergot", "other"}


@app.put("/days/{user_id}/{day}")
def put_day(user_id: str, day: date, body: DayIn) -> dict:
    """Tap-to-log from the app: replaces that day's facts and its migraine (or removes it)."""
    _user(user_id)
    today = date.today()
    if day > today + timedelta(days=1) or (today - day).days > 60:
        raise HTTPException(400, "date out of range")
    ds = day.isoformat()
    clean: dict[str, Any] = {}
    for k, (lo, hi) in DAY_FIELDS.items():
        v = body.day.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            clean[k] = min(max(float(v), lo), hi)
    for k in DAY_FLAGS:
        if isinstance(body.day.get(k), bool):
            clean[k] = body.day[k]
    if isinstance(body.day.get("prodrome"), list):
        clean["prodrome"] = sorted({p for p in body.day["prodrome"] if p in PRODROME})
    if isinstance(body.day.get("note"), str):
        clean["note"] = body.day["note"][:300]
    db.replace_day(user_id, ds, clean, status="logged" if day >= today else "backfilled")
    has = any(a["onset_date"] == ds for a in db.attacks(user_id))
    a = body.attack
    if a:
        meds = [{"name": str(m.get("name", ""))[:40], "type": m.get("type") if m.get("type") in MED_TYPES else "other"}
                for m in (a.get("meds") or []) if isinstance(m, dict) and m.get("name")]
        if has:  # replace so removed medicines go away
            db.delete_attack(user_id, ds)
        sev, rel = a.get("severity"), a.get("relief")
        db.add_attack(user_id, ds, severity=int(min(max(sev, 1), 3)) if isinstance(sev, (int, float)) else None,
                      aura=a.get("aura") if isinstance(a.get("aura"), bool) else None,
                      relief=int(min(max(rel, 0), 3)) if isinstance(rel, (int, float)) else None,
                      meds=meds, source="live" if day >= today else "backfill")
    elif has:
        db.delete_attack(user_id, ds)
    return {"ok": True, "day": db.get_day(user_id, ds)}


@app.post("/profile/{user_id}")
def post_profile(user_id: str, body: dict[str, Any]) -> dict:
    _user(user_id)
    clean: dict[str, Any] = {}
    if isinstance(body.get("has_cycle"), bool):
        clean["has_cycle"] = body["has_cycle"]
    if isinstance(body.get("cycle_len"), (int, float)):
        clean["cycle_len"] = int(min(max(body["cycle_len"], 18), 60))
    lp = body.get("last_period_start")
    if isinstance(lp, str):
        try:
            clean["last_period_start"] = date.fromisoformat(lp[:10]).isoformat()
        except ValueError:
            pass
    db.update_profile(user_id, clean)
    return {"ok": True, "saved": list(clean)}


@app.get("/days/{user_id}")
def get_days(user_id: str) -> dict:
    u = _user(user_id)
    return {"onboarding_done": u["onboarding_done"],
            "profile": {k: v for k, v in u["profile"].items() if not k.startswith("_")},
            "days": db.days(user_id), "attacks": db.attacks(user_id), "meals": db.meals(user_id)}


@app.post("/feedback")
def post_feedback(body: FeedbackIn) -> dict:
    text = body.text.strip()[:4000]
    if not text:
        raise HTTPException(400, "empty feedback")
    uid = body.user_id if body.user_id and db.get_user(body.user_id) else None
    rating = body.rating if isinstance(body.rating, int) and 1 <= body.rating <= 5 else None
    db.add_feedback(uid, text, rating)
    return {"ok": True}


# ---------- admin dashboard (token use per user, activity, feedback) ----------
ADMIN_PAGE = Path(__file__).resolve().parent / "static" / "admin.html"


def _admin(token: str | None) -> None:
    if not settings.admin_token:
        raise HTTPException(403, "admin disabled: set HALO_ADMIN_TOKEN on the server")
    if not token or not secrets.compare_digest(token, settings.admin_token):
        raise HTTPException(401, "wrong admin token")


@app.get("/admin", response_class=HTMLResponse)
def admin_page() -> str:
    return ADMIN_PAGE.read_text(encoding="utf-8")


@app.get("/admin/api/usage")
def admin_usage(days: int = 30, x_admin_token: str | None = Header(default=None)) -> dict:
    _admin(x_admin_token)
    rep = db.usage_report(days=min(max(days, 1), 365))
    rep["config"] = {"provider": settings.llm_provider, "chat_model": settings.chat_model,
                     "vision_model": settings.vision_model, "user_daily_tokens": settings.user_daily_tokens,
                     "priced_models": sorted(settings.prices)}
    return rep


@app.get("/health")
def health() -> dict:
    return {"ok": True, "population_model": forecaster.pop is not None, "llm": settings.llm_provider,
            "chat_model": settings.chat_model, "admin": bool(settings.admin_token), "time": datetime.now().isoformat()}
