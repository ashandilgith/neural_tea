"""Provider-neutral interface for the cloud language model.

Messages, tools and responses use the Anthropic Messages format (content blocks of type text,
image, tool_use, tool_result). The OpenAI adapter converts to and from Chat Completions.
Every response carries usage = {"input_tokens", "output_tokens"} and the model name, for the
per-user token dashboard.
"""
from __future__ import annotations

import json
from typing import Any, Protocol

import httpx

from ..config import settings


class LLM(Protocol):
    provider: str

    def create(self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
               max_tokens: int = 700, model: str | None = None) -> dict[str, Any]:
        """Return {"content": [blocks...], "stop_reason": str, "usage": {...}, "model": str}."""
        ...


class AnthropicLLM:
    provider = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        import anthropic  # imported here so other providers work without the SDK

        self.client = anthropic.Anthropic(api_key=api_key or settings.anthropic_api_key or None)
        self.model = model or settings.chat_model

    def create(self, *, system, messages, tools=None, max_tokens=700, model=None):
        m = model or self.model
        kw: dict[str, Any] = dict(model=m, system=system, messages=messages, max_tokens=max_tokens)
        if tools:
            kw["tools"] = tools
        resp = self.client.messages.create(**kw)
        return {"content": [b.model_dump(exclude_none=True) for b in resp.content], "stop_reason": resp.stop_reason,
                "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
                "model": m}


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        if m["role"] == "assistant":
            text = " ".join(b.get("text", "") for b in c if b["type"] == "text").strip()
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                     for b in c if b["type"] == "tool_use"]
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        parts = []
        for b in c:
            if b["type"] == "tool_result":
                content = b.get("content")
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                            "content": content if isinstance(content, str) else json.dumps(content)})
            elif b["type"] == "text":
                parts.append({"type": "text", "text": b["text"]})
            elif b["type"] == "image":
                src = b["source"]
                parts.append({"type": "image_url",
                              "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"}})
        if parts:
            out.append({"role": "user", "content": parts})
    return out


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t.get("input_schema", {"type": "object"})}}
            for t in tools]


class OpenAILLM:
    """OpenAI Chat Completions (or any compatible endpoint via OPENAI_BASE_URL)."""
    provider = "openai"

    def __init__(self, api_key: str | None = None, model: str | None = None, client: httpx.Client | None = None):
        self.key = api_key or settings.openai_api_key
        self.model = model or settings.chat_model
        self.http = client or httpx.Client(timeout=60)

    def create(self, *, system, messages, tools=None, max_tokens=700, model=None):
        m = model or self.model
        body: dict[str, Any] = {"model": m, "messages": to_openai_messages(system, messages),
                                "max_completion_tokens": max_tokens}
        if tools:
            body["tools"] = to_openai_tools(tools)
        r = self.http.post(f"{settings.openai_base_url}/chat/completions", json=body,
                           headers={"Authorization": f"Bearer {self.key}"})
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        blocks: list[dict] = []
        if msg.get("content"):
            blocks.append({"type": "text", "text": msg["content"]})
        for call in msg.get("tool_calls") or []:
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            blocks.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"], "input": args})
        u = data.get("usage") or {}
        return {"content": blocks, "stop_reason": "tool_use" if msg.get("tool_calls") else "end_turn",
                "usage": {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)},
                "model": data.get("model", m)}


def get_llm() -> LLM:
    if settings.llm_provider == "openai":
        return OpenAILLM()
    if settings.llm_provider == "anthropic":
        return AnthropicLLM()
    from .fake import FakeLLM
    return FakeLLM()
