"""Provider-neutral interface for the cloud language model.

Messages, tools and responses use the Anthropic Messages format (content blocks of type text,
image, tool_use, tool_result). Another provider can be added by converting to and from it.
"""
from __future__ import annotations

from typing import Any, Protocol

from ..config import settings


class LLM(Protocol):
    def create(self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
               max_tokens: int = 700, model: str | None = None) -> dict[str, Any]:
        """Return {"content": [blocks...], "stop_reason": str}."""
        ...


class AnthropicLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        import anthropic  # imported here so tests run without the SDK

        self.client = anthropic.Anthropic(api_key=api_key or settings.anthropic_api_key or None)
        self.model = model or settings.chat_model

    def create(self, *, system, messages, tools=None, max_tokens=700, model=None):
        kw: dict[str, Any] = dict(model=model or self.model, system=system, messages=messages, max_tokens=max_tokens)
        if tools:
            kw["tools"] = tools
        resp = self.client.messages.create(**kw)
        return {"content": [b.model_dump() for b in resp.content], "stop_reason": resp.stop_reason}


def get_llm() -> LLM:
    if settings.llm_provider == "fake":
        from .fake import FakeLLM
        return FakeLLM()
    return AnthropicLLM()
