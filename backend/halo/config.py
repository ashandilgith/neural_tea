"""Settings read from environment variables (see .env.example). Secrets live only in the server environment."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


# USD per 1M tokens (input, output). Prices change: override with HALO_PRICES='{"model": [in, out], ...}'.
DEFAULT_PRICES = {
    "gpt-4o-mini": [0.15, 0.60],
    "gpt-4o": [2.50, 10.00],
}


def _provider() -> str:
    p = _env("HALO_LLM", "auto").lower()
    if p != "auto":
        return p
    if _env("OPENAI_API_KEY"):
        return "openai"
    if _env("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "fake"


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: _env("HALO_DB", "halo.db"))
    model_dir: str = field(default_factory=lambda: _env("HALO_MODEL_DIR", "models"))

    # Cloud language model: openai | anthropic | fake. "auto" picks whichever key is set.
    llm_provider: str = field(default_factory=_provider)
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY"))
    chat_model: str = ""
    vision_model: str = ""

    # Speech. "client" = the phone/browser does it (default, free). "openai" = server-side.
    stt_provider: str = field(default_factory=lambda: _env("HALO_STT", "client"))
    tts_provider: str = field(default_factory=lambda: _env("HALO_TTS", "client"))

    # Admin dashboard (/admin). Disabled when empty.
    admin_token: str = field(default_factory=lambda: _env("HALO_ADMIN_TOKEN"))
    # Per-user daily token cap, to protect the bill when sharing the link. 0 = no cap.
    user_daily_tokens: int = field(default_factory=lambda: int(_env("HALO_USER_DAILY_TOKENS", "150000")))
    prices: dict = field(default_factory=lambda: {**DEFAULT_PRICES, **json.loads(_env("HALO_PRICES", "{}") or "{}")})

    # Modelling knobs.
    prior_half_days: float = float(_env("HALO_PRIOR_HALF_DAYS", "30"))
    missing_policy: str = field(default_factory=lambda: _env("HALO_MISSING_POLICY", "soft"))  # exclude | soft

    def __post_init__(self) -> None:
        chat_default = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5"}.get(self.llm_provider, "fake")
        vision_default = {"openai": "gpt-4o-mini", "anthropic": "claude-sonnet-5-5"}.get(self.llm_provider, "fake")
        self.chat_model = _env("HALO_CHAT_MODEL", chat_default)
        self.vision_model = _env("HALO_VISION_MODEL", vision_default)

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float | None:
        p = self.prices.get(model)
        if not p:
            return None
        return (input_tokens * p[0] + output_tokens * p[1]) / 1_000_000


settings = Settings()
