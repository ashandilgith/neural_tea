"""Meal photos -> ingredients, migraine-relevant flags and time eaten, via the cloud vision model."""
from __future__ import annotations

import base64
import io
import json
import re
from datetime import datetime

from .config import settings
from .llm.prompts import VISION_PROMPT


def photo_time(image: bytes) -> datetime | None:
    """When the photo was taken, from EXIF (DateTimeOriginal), if present."""
    try:
        from PIL import Image
        exif = Image.open(io.BytesIO(image)).getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)  # DateTimeOriginal, else DateTime
        return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S") if raw else None
    except Exception:
        return None


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def analyze_meal(llm, image: bytes, media_type: str = "image/jpeg", taken_at: datetime | None = None) -> dict:
    if media_type not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
        raise ValueError("unsupported image type")
    resp = llm.create(
        system=VISION_PROMPT, model=settings.vision_model, max_tokens=600,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                         "data": base64.b64encode(image).decode()}},
            {"type": "text", "text": "Analyse this meal."}]}])
    text = " ".join(b.get("text", "") for b in resp["content"] if b["type"] == "text")
    out = parse_json(text) or {"is_food": True, "summary": "a meal", "flags": {}, "confidence": 0}
    when = photo_time(image) or taken_at or datetime.now()
    if out.get("clock_time_visible") and re.match(r"^\d{1,2}:\d{2}$", str(out["clock_time_visible"])):
        out["time"] = out["clock_time_visible"]
    else:
        out["time"] = when.strftime("%H:%M")
    out["date"] = when.date().isoformat()
    out["flags"] = {k: bool(v) for k, v in (out.get("flags") or {}).items()}
    out["_resp"] = {"usage": resp.get("usage"), "model": resp.get("model")}  # harness records token use
    # the feature builder reads aged_cheese / processed_meat / chocolate from here
    return out
