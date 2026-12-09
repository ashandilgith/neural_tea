"""HTTP API for the app. Run: uvicorn halo.api:app --reload

Authentication is not included: put this behind your auth (e.g. Supabase/Firebase JWT) and derive
user_id from the token, never from the request body, before going live.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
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


@app.get("/forecast/{user_id}")
def get_forecast(user_id: str, for_date: date | None = None) -> dict:
    _user(user_id)
    try:
        weather.refresh_user(db, user_id)
    except Exception:
        pass  # forecast still works without fresh weather
    return forecaster.forecast(user_id, for_date)


@app.get("/triggers/{user_id}")
def get_triggers(user_id: str) -> dict:
    _user(user_id)
    return forecaster.triggers(user_id)


@app.get("/days/{user_id}")
def get_days(user_id: str) -> dict:
    u = _user(user_id)
    return {"profile": {k: v for k, v in u["profile"].items() if not k.startswith("_")},
            "days": db.days(user_id), "attacks": db.attacks(user_id), "meals": db.meals(user_id)}


@app.get("/health")
def health() -> dict:
    return {"ok": True, "population_model": forecaster.pop is not None, "time": datetime.now().isoformat()}
