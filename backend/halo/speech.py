"""Speech in and out. Default "client": the phone/browser does it (Web Speech API, iOS/Android speech),
which is fastest and keeps audio on the device. Set HALO_STT / HALO_TTS to "openai" to do it server-side."""
from __future__ import annotations

import os

import httpx

from .config import settings

STT_MODEL = os.environ.get("HALO_STT_MODEL", "gpt-4o-mini-transcribe")
TTS_MODEL = os.environ.get("HALO_TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.environ.get("HALO_TTS_VOICE", "sage")


class SpeechNotConfigured(RuntimeError):
    pass


def transcribe(audio: bytes, filename: str = "audio.webm") -> str:
    if settings.stt_provider != "openai" or not settings.openai_api_key:
        raise SpeechNotConfigured("speech-to-text runs on the client; set HALO_STT=openai to use the server")
    r = httpx.post("https://api.openai.com/v1/audio/transcriptions",
                   headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                   files={"file": (filename, audio)}, data={"model": STT_MODEL}, timeout=60)
    r.raise_for_status()
    return r.json().get("text", "")


def synthesize(text: str) -> bytes:
    if settings.tts_provider != "openai" or not settings.openai_api_key:
        raise SpeechNotConfigured("text-to-speech runs on the client; set HALO_TTS=openai to use the server")
    r = httpx.post("https://api.openai.com/v1/audio/speech",
                   headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                   json={"model": TTS_MODEL, "voice": TTS_VOICE, "input": text[:2000], "format": "mp3"}, timeout=60)
    r.raise_for_status()
    return r.content
