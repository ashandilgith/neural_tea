"""Settings read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: _env("HALO_DB", "halo.db"))
    model_dir: str = field(default_factory=lambda: _env("HALO_MODEL_DIR", "models"))

    # Cloud language model used for chat, onboarding and meal photos.
    llm_provider: str = field(default_factory=lambda: _env("HALO_LLM", "anthropic"))  # anthropic | fake
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY"))
    chat_model: str = field(default_factory=lambda: _env("HALO_CHAT_MODEL", "claude-haiku-5-5"))
    vision_model: str = field(default_factory=lambda: _env("HALO_VISION_MODEL", "claude-sonnet-5-5"))

    # Speech. "client" means the app does speech-to-text and text-to-speech itself.
    stt_provider: str = field(default_factory=lambda: _env("HALO_STT", "client"))  # client | openai
    tts_provider: str = field(default_factory=lambda: _env("HALO_TTS", "client"))  # client | openai
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))

    # Modelling knobs.
    prior_half_days: float = float(_env("HALO_PRIOR_HALF_DAYS", "30"))  # onboarding weight halves after this many logged days
    missing_policy: str = field(default_factory=lambda: _env("HALO_MISSING_POLICY", "soft"))  # exclude | soft


settings = Settings()
