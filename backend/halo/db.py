"""SQLite storage. One row per user per day, plus attacks, meals, weather, indoor readings and chat.

Swap for Postgres in production; the SQL is plain and portable.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  onboarding_done INTEGER NOT NULL DEFAULT 0,
  profile TEXT NOT NULL DEFAULT '{}'          -- onboarding answers (JSON)
);
-- status: logged (checked in that day) | backfilled (told us later) | inferred
CREATE TABLE IF NOT EXISTS days (
  user_id TEXT NOT NULL, date TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'logged',
  data TEXT NOT NULL DEFAULT '{}',            -- sleep, stress, caffeine, prodrome ... (JSON)
  no_attack INTEGER,                          -- 1 = confirmed migraine-free, 0 = had one, NULL = unknown
  updated_at TEXT NOT NULL,
  PRIMARY KEY (user_id, date)
);
CREATE TABLE IF NOT EXISTS attacks (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
  onset_date TEXT NOT NULL, onset_time TEXT, end_date TEXT,
  severity INTEGER, aura INTEGER, relief INTEGER,
  meds TEXT NOT NULL DEFAULT '[]', source TEXT NOT NULL DEFAULT 'live',  -- live | backfill
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meals (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
  date TEXT NOT NULL, time TEXT, source TEXT NOT NULL,   -- photo | voice | tap
  description TEXT, analysis TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS weather_hourly (
  user_id TEXT NOT NULL, ts TEXT NOT NULL,
  pressure_hpa REAL, temp_c REAL, humidity REAL,
  PRIMARY KEY (user_id, ts)
);
CREATE TABLE IF NOT EXISTS indoor_readings (
  user_id TEXT NOT NULL, ts TEXT NOT NULL, temp_c REAL, humidity REAL, source TEXT,
  PRIMARY KEY (user_id, ts, source)
);
CREATE TABLE IF NOT EXISTS chat (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
  ts TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, mode TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
  user_id TEXT NOT NULL, for_date TEXT NOT NULL, made_at TEXT NOT NULL,
  p REAL NOT NULL, p_population REAL, details TEXT,
  PRIMARY KEY (user_id, for_date)
);
CREATE INDEX IF NOT EXISTS ix_attacks_user ON attacks(user_id, onset_date);
CREATE INDEX IF NOT EXISTS ix_meals_user ON meals(user_id, date);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class DB:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # ---- users ----
    def create_user(self, user_id: str | None = None) -> str:
        uid = user_id or uuid.uuid4().hex[:12]
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO users(id, created_at) VALUES (?,?)", (uid, now()))
        return uid

    def get_user(self, uid: str) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        if not r:
            return None
        return {"id": r["id"], "created_at": r["created_at"], "onboarding_done": bool(r["onboarding_done"]),
                "profile": json.loads(r["profile"])}

    def update_profile(self, uid: str, fields: dict[str, Any], done: bool | None = None) -> dict[str, Any]:
        u = self.get_user(uid)
        if u is None:
            raise KeyError(uid)
        prof = {**u["profile"], **fields}
        with self.tx() as c:
            c.execute("UPDATE users SET profile=? WHERE id=?", (json.dumps(prof), uid))
            if done is not None:
                c.execute("UPDATE users SET onboarding_done=? WHERE id=?", (int(done), uid))
        return prof

    def list_users(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT id FROM users")]

    # ---- days ----
    def get_day(self, uid: str, d: str) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM days WHERE user_id=? AND date=?", (uid, d)).fetchone()
        if not r:
            return None
        return {"date": r["date"], "status": r["status"], "no_attack": r["no_attack"], **json.loads(r["data"])}

    def upsert_day(self, uid: str, d: str, fields: dict[str, Any], status: str = "logged",
                   no_attack: int | None = None) -> dict[str, Any]:
        cur = self.get_day(uid, d) or {}
        data = {k: v for k, v in cur.items() if k not in ("date", "status", "no_attack")}
        for k, v in fields.items():
            if k == "prodrome" and isinstance(v, list):
                data[k] = sorted(set(data.get(k, [])) | set(v))
            elif v is not None:
                data[k] = v
        rank = {"inferred": 0, "backfilled": 1, "logged": 2}
        st = max(status, cur.get("status", status), key=lambda s: rank.get(s, 0))
        na = no_attack if no_attack is not None else cur.get("no_attack")
        with self.tx() as c:
            c.execute("""INSERT INTO days(user_id,date,status,data,no_attack,updated_at) VALUES (?,?,?,?,?,?)
                         ON CONFLICT(user_id,date) DO UPDATE SET status=excluded.status, data=excluded.data,
                         no_attack=excluded.no_attack, updated_at=excluded.updated_at""",
                      (uid, d, st, json.dumps(data), na, now()))
        return self.get_day(uid, d)  # type: ignore[return-value]

    def days(self, uid: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM days WHERE user_id=? ORDER BY date", (uid,)).fetchall()
        return [{"date": r["date"], "status": r["status"], "no_attack": r["no_attack"], **json.loads(r["data"])} for r in rows]

    # ---- attacks ----
    def add_attack(self, uid: str, onset_date: str, *, onset_time: str | None = None, severity: int | None = None,
                   aura: bool | None = None, relief: int | None = None, meds: list[dict] | None = None,
                   end_date: str | None = None, source: str = "live") -> str:
        existing = self.conn.execute("SELECT id, meds FROM attacks WHERE user_id=? AND onset_date=?",
                                     (uid, onset_date)).fetchone()
        if existing:  # one attack per onset day: merge
            old = json.loads(existing["meds"])
            names = {m.get("name", "").lower() for m in old}
            merged = old + [m for m in (meds or []) if m.get("name", "").lower() not in names]
            sets, vals = ["meds=?"], [json.dumps(merged)]
            for col, v in (("onset_time", onset_time), ("severity", severity), ("aura", aura),
                           ("relief", relief), ("end_date", end_date)):
                if v is not None:
                    sets.append(f"{col}=?"); vals.append(int(v) if isinstance(v, bool) else v)
            with self.tx() as c:
                c.execute(f"UPDATE attacks SET {', '.join(sets)} WHERE id=?", (*vals, existing["id"]))
            aid = existing["id"]
        else:
            aid = uuid.uuid4().hex[:12]
            with self.tx() as c:
                c.execute("""INSERT INTO attacks(id,user_id,onset_date,onset_time,end_date,severity,aura,relief,meds,source,created_at)
                             VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                          (aid, uid, onset_date, onset_time, end_date, severity,
                           None if aura is None else int(aura), relief, json.dumps(meds or []), source, now()))
        self.upsert_day(uid, onset_date, {}, status="backfilled" if source == "backfill" else "logged", no_attack=0)
        return aid

    def attacks(self, uid: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM attacks WHERE user_id=? ORDER BY onset_date", (uid,)).fetchall()
        return [{**dict(r), "meds": json.loads(r["meds"])} for r in rows]

    # ---- meals ----
    def add_meal(self, uid: str, d: str, time: str | None, source: str, description: str | None,
                 analysis: dict[str, Any] | None = None) -> str:
        mid = uuid.uuid4().hex[:12]
        with self.tx() as c:
            c.execute("INSERT INTO meals VALUES (?,?,?,?,?,?,?,?)",
                      (mid, uid, d, time, source, description, json.dumps(analysis or {}), now()))
        return mid

    def meals(self, uid: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM meals WHERE user_id=? ORDER BY date, time", (uid,)).fetchall()
        return [{**dict(r), "analysis": json.loads(r["analysis"])} for r in rows]

    # ---- weather / indoor ----
    def put_weather(self, uid: str, rows: list[tuple[str, float | None, float | None, float | None]]) -> None:
        with self.tx() as c:
            c.executemany("INSERT OR REPLACE INTO weather_hourly VALUES (?,?,?,?,?)", [(uid, *r) for r in rows])

    def weather(self, uid: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT ts, pressure_hpa, temp_c, humidity FROM weather_hourly WHERE user_id=? ORDER BY ts", (uid,))]

    def put_indoor(self, uid: str, rows: list[tuple[str, float | None, float | None, str]]) -> None:
        with self.tx() as c:
            c.executemany("INSERT OR REPLACE INTO indoor_readings VALUES (?,?,?,?,?)", [(uid, *r) for r in rows])

    def indoor(self, uid: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT ts, temp_c, humidity, source FROM indoor_readings WHERE user_id=? ORDER BY ts", (uid,))]

    # ---- chat ----
    def add_chat(self, uid: str, role: str, content: Any, mode: str | None = None) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO chat(user_id,ts,role,content,mode) VALUES (?,?,?,?,?)",
                      (uid, now(), role, json.dumps(content), mode))

    def chat_history(self, uid: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM chat WHERE user_id=? ORDER BY id DESC LIMIT ?", (uid, limit)).fetchall()
        return [{"role": r["role"], "content": json.loads(r["content"]), "mode": r["mode"]} for r in reversed(rows)]

    # ---- predictions ----
    def save_prediction(self, uid: str, for_date: str, p: float, p_pop: float | None, details: dict) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?,?)",
                      (uid, for_date, now(), p, p_pop, json.dumps(details)))


def iso(d: date) -> str:
    return d.isoformat()
