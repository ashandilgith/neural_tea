"""Scripted stand-in for the cloud model, for tests and offline demos.

Give it a list of responses (each a list of content blocks) or a function (system, messages, tools) -> blocks.
With nothing scripted it replies with a short acknowledgement and no tool calls.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable


def text(t: str) -> dict:
    return {"type": "text", "text": t}


def tool(name: str, args: dict, id_: str | None = None) -> dict:
    tool.n = getattr(tool, "n", 0) + 1  # type: ignore[attr-defined]
    return {"type": "tool_use", "id": id_ or f"tu_{tool.n}", "name": name, "input": args}  # type: ignore[attr-defined]


class FakeLLM:
    provider = "fake"

    def __init__(self, script: list[list[dict]] | Callable[..., list[dict]] | None = None):
        self.calls: list[dict[str, Any]] = []
        self._fn = script if callable(script) else None
        self._q = deque(script or []) if not callable(script) else deque()

    def push(self, *blocks: dict) -> None:
        self._q.append(list(blocks))

    def create(self, *, system, messages, tools=None, max_tokens=700, model=None):
        self.calls.append({"system": system, "messages": messages, "tools": tools, "model": model})
        if self._fn:
            blocks = self._fn(system, messages, tools)
        elif self._q:
            blocks = self._q.popleft()
        else:
            blocks = [text("Thanks, noted.")]
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        n_in = (len(system) + len(str(messages))) // 4
        n_out = len(str(blocks)) // 4
        return {"content": blocks, "stop_reason": stop, "model": model or "fake",
                "usage": {"input_tokens": n_in, "output_tokens": n_out}}
