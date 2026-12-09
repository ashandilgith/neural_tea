"""Conversation harness: one call per thing the person says (text, transcribed voice or a meal photo).

    person -> [red-flag check] -> mode (onboarding | daily) -> cloud model with tools -> run tools -> reply

The loop runs until the model stops calling tools (max 6 rounds). Every turn is stored in the chat table.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Callable

from ..config import settings
from ..db import DB
from .prompts import daily_prompt, onboarding_prompt
from .tools import DAILY_TOOLS, ONBOARDING_TOOLS, ToolRunner, unknown_days

RED_FLAGS = re.compile(
    r"worst headache (of my life|ever)|thunderclap|can'?t (move|feel) (my )?(arm|leg|face|one side)|"
    r"(face|arm|leg) (is )?(numb|drooping|weak)|slurr|can'?t (speak|talk|get words)|confus|passed out|faint|"
    r"stiff neck.*fever|fever.*stiff neck|hit my head|head injury|aura.*(hours|all day)", re.I)
CAP_REPLY = ("I've reached today's chat limit for your account, but your taps on the Today screen still save. "
             "Talk to you tomorrow.")
URGENT_REPLY = ("That could be serious and needs a doctor now. Please call your local emergency number "
                "or go to the emergency room straight away, and don't drive yourself.")


class Harness:
    def __init__(self, db: DB, llm, forecast_fn: Callable[[str], dict] | None = None,
                 geocode_fn: Callable[[str], tuple[float, float] | None] | None = None,
                 vision_fn: Callable[..., dict] | None = None, max_rounds: int = 6):
        self.db, self.llm = db, llm
        self.forecast_fn, self.geocode_fn, self.vision_fn = forecast_fn, geocode_fn, vision_fn
        self.max_rounds = max_rounds

    def _record(self, uid: str, resp: dict, purpose: str) -> None:
        u = resp.get("usage") or {}
        model = resp.get("model") or "unknown"
        tin, tout = int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0)
        self.db.add_usage(uid, getattr(self.llm, "provider", "unknown"), model, purpose, tin, tout,
                          settings.cost(model, tin, tout))

    def _history(self, uid: str, mode: str, n: int = 12) -> list[dict]:
        msgs = []
        for m in self.db.chat_history(uid, n):
            if m["mode"] != mode or m["role"] not in ("user", "assistant"):
                continue
            if msgs and msgs[-1]["role"] == m["role"]:
                msgs[-1]["content"] += "\n" + str(m["content"])
            else:
                msgs.append({"role": m["role"], "content": str(m["content"])})
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
        return msgs

    def handle(self, uid: str, text: str, *, image: bytes | None = None, image_type: str = "image/jpeg",
               now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now()
        today = now.date()
        user = self.db.get_user(uid)
        if user is None:
            raise KeyError(uid)
        text = (text or "").strip()

        if text and RED_FLAGS.search(text):
            self.db.add_chat(uid, "user", text, "urgent")
            self.db.add_chat(uid, "assistant", URGENT_REPLY, "urgent")
            return {"reply": URGENT_REPLY, "mode": "urgent", "urgent": True, "saved": []}

        if settings.user_daily_tokens and self.db.tokens_today(uid) >= settings.user_daily_tokens:
            return {"reply": CAP_REPLY, "mode": "capped", "urgent": False, "saved": []}

        mode = "daily" if user["onboarding_done"] else "onboarding"
        runner = ToolRunner(self.db, uid, today,
                            forecast_fn=(lambda: self.forecast_fn(uid)) if self.forecast_fn else None,
                            geocode_fn=self.geocode_fn)
        meal_note = None
        if image is not None and self.vision_fn:
            meal = self.vision_fn(image, image_type, taken_at=now)
            usage = meal.pop("_resp", None)
            if usage:
                self._record(uid, usage, "vision")
            if meal.get("is_food", True):
                self.db.add_meal(uid, meal.get("date", today.isoformat()), meal.get("time"), "photo",
                                 meal.get("summary"), meal)
                runner.saved.append("meal photo")
                meal_note = f"[They sent a meal photo, already logged: {meal.get('summary', 'a meal')} at {meal.get('time')}]"

        if mode == "onboarding":
            system, tools = onboarding_prompt(user["profile"], today.isoformat()), ONBOARDING_TOOLS
        else:
            prof = {k: v for k, v in user["profile"].items() if not k.startswith("_")}
            ctx = {"now": now.isoformat(timespec="minutes"), "weekday": today.strftime("%A"),
                   "today_record": self.db.get_day(uid, today.isoformat()) or {},
                   "attack_today": any(a["onset_date"] == today.isoformat() for a in self.db.attacks(uid)),
                   "unknown_days": unknown_days(self.db, uid, today),
                   "profile": {k: prof.get(k) for k in ("name", "has_cycle", "last_period_start", "cycle_len",
                                                        "typical_sleep_hrs", "acute_meds", "on_preventive")}}
            system, tools = daily_prompt(ctx), DAILY_TOOLS

        user_text = "\n".join(t for t in (meal_note, text) if t) or "(no words)"
        messages = self._history(uid, mode) + [{"role": "user", "content": user_text}]
        reply_parts: list[str] = []
        for _ in range(self.max_rounds):
            resp = self.llm.create(system=system, messages=messages, tools=tools)
            self._record(uid, resp, mode)
            blocks = resp["content"]
            reply_parts = [b["text"] for b in blocks if b["type"] == "text" and b.get("text", "").strip()]
            uses = [b for b in blocks if b["type"] == "tool_use"]
            if not uses:
                break
            messages.append({"role": "assistant", "content": blocks})
            results = [{"type": "tool_result", "tool_use_id": u["id"],
                        "content": str(runner.run(u["name"], u.get("input") or {}))} for u in uses]
            messages.append({"role": "user", "content": results})
        reply = " ".join(reply_parts).strip() or "Noted."
        self.db.add_chat(uid, "user", user_text, mode)
        self.db.add_chat(uid, "assistant", reply, mode)
        new_mode = "daily" if (mode == "daily" or runner.finished) else "onboarding"
        return {"reply": reply, "mode": new_mode, "urgent": False, "saved": runner.saved,
                "onboarding_done": new_mode == "daily"}
