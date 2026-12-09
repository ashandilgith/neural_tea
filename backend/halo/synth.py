"""Synthetic cohort for testing the pipeline end to end.

Each simulated person has hidden ("true") sensitivities to a few triggers, a menstrual cycle (or not),
regional weather and sometimes an indoor sensor. Behaviour that real data has is built in on purpose:
  * people often don't log on migraine days, and some of those days get backfilled later;
  * prodrome happens the day before an attack, and food cravings make them eat chocolate,
    so chocolate *looks* like a trigger without being one;
  * self-reported triggers in onboarding are noisy (some true ones missing, some false ones added).
The hidden truth is stored in profile["_truth"] for evaluation only; models never read keys starting with "_".
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .db import DB

PRODROME = ["yawning", "cravings", "neck", "tired", "light", "focus"]
REGIONS = [(14.6, 121.0), (51.5, -0.1), (40.7, -74.0), (-33.9, 151.2), (1.35, 103.8)]


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def _sig(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


def regional_weather(rng: np.random.Generator, n_days: int, start: date) -> list[list[tuple]]:
    """3-hourly pressure/temperature/humidity series per region (AR process with fronts)."""
    out = []
    steps = n_days * 8
    for lat, _ in REGIONS:
        p = np.empty(steps); p[0] = 1013
        for i in range(1, steps):
            p[i] = p[i - 1] + 0.12 * (1013 - p[i - 1]) * 0.1 + rng.normal(0, 0.9)
            if rng.random() < 0.004:  # occasional front
                p[i] -= rng.uniform(4, 10)
        hours = np.arange(steps) * 3
        base_t = 28 if abs(lat) < 20 else 14
        t = base_t + 4 * np.sin((hours % 24 - 9) / 24 * 2 * np.pi) + rng.normal(0, 1.2, steps)
        h = np.clip(65 + rng.normal(0, 8, steps) - (p - 1013), 20, 100)
        rows = []
        for i in range(steps):
            ts = (start + timedelta(hours=int(hours[i]))).isoformat() if isinstance(start, date) else None
            rows.append((ts, round(float(p[i]), 1), round(float(t[i]), 1), round(float(h[i]), 0)))
        out.append(rows)
    return out


def make_cohort(db: DB, n_users: int = 200, n_days: int = 180, seed: int = 7,
                end: date | None = None) -> list[str]:
    rng = np.random.default_rng(seed)
    end = end or date.today()
    start = end - timedelta(days=n_days - 1)
    from datetime import datetime
    start_dt = datetime(start.year, start.month, start.day)
    weather = regional_weather(rng, n_days + 2, start_dt)
    uids = []
    for _ in range(n_users):
        uids.append(_make_user(db, rng, start, n_days, weather))
    return uids


def _make_user(db: DB, rng: np.random.Generator, start: date, n_days: int, weather: list) -> str:
    uid = db.create_user()
    region = int(rng.integers(len(REGIONS)))
    mmd = float(np.clip(rng.lognormal(np.log(5), 0.55), 1, 16))  # true monthly migraine days
    base = _logit(mmd / 30 * 0.55)  # baseline before exposures push it up
    has_cycle = rng.random() < 0.65
    cyc_len = int(rng.integers(26, 33))
    first_period = start - timedelta(days=int(rng.integers(0, cyc_len)))
    sens = {
        "short_sleep": rng.normal(0.9, 0.3) if rng.random() < 0.6 else 0.0,
        "letdown": rng.normal(0.9, 0.3) if rng.random() < 0.45 else 0.0,
        "long_fast": rng.normal(0.8, 0.3) if rng.random() < 0.4 else 0.0,
        "alcohol": rng.normal(0.8, 0.3) if rng.random() < 0.35 else 0.0,
        "pressure_drop": rng.normal(0.9, 0.3) if rng.random() < 0.3 else 0.0,
        "ac_cold": rng.normal(0.7, 0.3) if rng.random() < 0.2 else 0.0,
        "caffeine_withdrawal": rng.normal(0.8, 0.3) if rng.random() < 0.3 else 0.0,
        "aged_food": rng.normal(0.7, 0.3) if rng.random() < 0.15 else 0.0,
        "menstrual": (rng.normal(1.4, 0.4) if rng.random() < 0.7 else 0.0) if has_cycle else 0.0,
        "exercise": -0.3,
    }
    typical_sleep = float(np.clip(rng.normal(7.0, 0.6), 5.5, 8.5))
    typical_caf = int(rng.integers(0, 4))
    adherence = float(rng.beta(8, 2))
    has_sensor = rng.random() < 0.35
    office_ac = rng.random() < 0.5

    # ---- onboarding answers (noisy self-report) ----
    names = {"short_sleep": "poor sleep", "letdown": "stress", "long_fast": "skipping meals", "alcohol": "alcohol",
             "pressure_drop": "weather", "ac_cold": "air conditioning", "caffeine_withdrawal": "caffeine",
             "aged_food": "aged cheese", "menstrual": "period"}
    reported = []
    for k, label in names.items():
        if sens[k] > 0 and rng.random() < 0.7:
            reported.append({"trigger": label, "confidence": round(float(rng.uniform(0.5, 1.0)), 2)})
    for label in ("chocolate", "weather", "bright light"):  # popular beliefs, often wrong
        if rng.random() < 0.35 and not any(r["trigger"] == label for r in reported):
            reported.append({"trigger": label, "confidence": round(float(rng.uniform(0.3, 0.9)), 2)})
    lat, lon = REGIONS[region]
    db.update_profile(uid, {
        "age": int(rng.integers(18, 60)), "sex": "female" if has_cycle or rng.random() < 0.5 else "male",
        "has_cycle": has_cycle, "cycle_len": cyc_len if has_cycle else None,
        "last_period_start": first_period.isoformat() if has_cycle else None,
        "migraine_days_per_month": round(mmd * float(rng.uniform(0.7, 1.3))),
        "typical_sleep_hrs": round(typical_sleep, 1), "typical_caffeine_cups": typical_caf,
        "alcohol_per_week": int(rng.integers(0, 6)), "lat": lat, "lon": lon,
        "has_indoor_sensor": has_sensor, "works_in_ac": office_ac,
        "self_reported_triggers": reported, "on_preventive": bool(rng.random() < 0.3),
        "_truth": {"mmd": mmd, "sens": {k: round(float(v), 2) for k, v in sens.items()}},
    }, done=True)

    # ---- weather for this user's region ----
    wrows = weather[region]
    db.put_weather(uid, wrows)
    wp = np.array([r[1] for r in wrows]).reshape(-1, 8)
    wt = np.array([r[2] for r in wrows]).reshape(-1, 8)

    # ---- simulate days ----
    stress_prev, attack_today, last_attack = 1, False, -10
    pending_prodrome: list[str] = []
    attacks: set[int] = set()
    rec: list[dict] = []
    for i in range(n_days):
        d = start + timedelta(days=i)
        sleep = float(np.clip(rng.normal(typical_sleep, 0.9) - (1.2 if attack_today else 0), 3, 11))
        stress = int(np.clip(round(stress_prev * 0.5 + rng.normal(1.2, 0.9) + (1 if d.weekday() < 5 else -0.6)), 0, 3))
        caf = int(max(0, typical_caf + rng.integers(-2, 2))) if rng.random() < 0.85 else 0
        alc = int(rng.poisson(0.35 if d.weekday() >= 4 else 0.12))
        exercise = rng.random() < 0.3
        meal_times = [8 + rng.normal(0, 0.7), 12.5 + rng.normal(0, 0.7), 19 + rng.normal(0, 0.8)]
        skipped = rng.random() < 0.12
        if skipped:
            meal_times.pop(int(rng.integers(0, 2)))
        aged = rng.random() < 0.08
        cravings_today = "cravings" in pending_prodrome
        choc = rng.random() < (0.55 if cravings_today else 0.06)
        indoor_ac = office_ac and d.weekday() < 5 and rng.random() < 0.85
        indoor_t = (21.5 if indoor_ac else float(wt[i].mean())) + rng.normal(0, 0.8)
        cyc_day = ((d - first_period).days % cyc_len) + 1 if has_cycle else None

        # hazard for onset TOMORROW, from today's exposures
        tomorrow = d + timedelta(days=1)
        cyc_tom = ((tomorrow - first_period).days % cyc_len) + 1 if has_cycle else None
        gaps = np.diff(sorted(meal_times + [meal_times[0] + 24]))
        long_fast = float(gaps[:-1].max()) >= 7 if len(gaps) > 1 else True
        p_drop = float(wp[i + 1].min() - wp[i].mean()) if i + 1 < len(wp) else 0.0
        x = base
        x += sens["short_sleep"] * (sleep < typical_sleep - 1.2)
        x += sens["letdown"] * (stress_prev >= 2 and stress <= 1)
        x += sens["long_fast"] * long_fast
        x += sens["alcohol"] * (alc >= 2)
        x += sens["pressure_drop"] * (p_drop <= -5)
        x += sens["ac_cold"] * (indoor_ac and float(wt[i].mean()) - indoor_t > 6)
        x += sens["caffeine_withdrawal"] * (typical_caf >= 2 and caf == 0)
        x += sens["aged_food"] * aged
        x += sens["menstrual"] * (cyc_tom is not None and (cyc_tom <= 3 or cyc_tom >= cyc_len - 1))
        x += sens["exercise"] * exercise
        x -= 1.2 * (i + 1 - last_attack <= 2)  # refractory period
        attack_tom = rng.random() < _sig(x)
        prodrome_today = list(pending_prodrome)
        pending_prodrome = []
        if attack_tom:
            attacks.add(i + 1); last_attack = i + 1
            if rng.random() < 0.65:  # prodrome shows up the day before
                k = int(rng.integers(1, 4))
                pending_prodrome = []  # it's for *today's* log
                prodrome_today = sorted(set(prodrome_today) | set(rng.choice(PRODROME, k, replace=False).tolist()))
                if "cravings" in prodrome_today and not choc:
                    choc = rng.random() < 0.5
        rec.append(dict(i=i, d=d, sleep=sleep, stress=stress, caf=caf, alc=alc, exercise=exercise,
                        meal_times=meal_times, skipped=skipped, aged=aged, choc=choc, indoor_t=indoor_t,
                        indoor_ac=indoor_ac, cyc_day=cyc_day, prodrome=prodrome_today))
        stress_prev, attack_today = stress, (i in attacks)

    # ---- what the person actually logs ----
    for r in rec:
        i, d = r["i"], r["d"]
        had = i in attacks
        logs = rng.random() < (adherence * (0.25 if had else 1.0))
        ds = d.isoformat()
        if logs:
            db.upsert_day(uid, ds, {
                "sleep_hrs": round(r["sleep"], 1), "stress": r["stress"], "caffeine": r["caf"],
                "alcohol": r["alc"], "exercise": bool(r["exercise"]), "prodrome": r["prodrome"],
                "period": bool(r["cyc_day"] and r["cyc_day"] <= 5), "in_ac": bool(r["indoor_ac"]),
            }, status="logged", no_attack=0 if had else 1)
            for t in r["meal_times"]:
                hh = int(t) % 24
                db.add_meal(uid, ds, f"{hh:02d}:{int((t % 1) * 60):02d}", "tap", None, {
                    "flags": {"aged_cheese": bool(r["aged"] and t == r["meal_times"][-1]),
                              "chocolate": bool(r["choc"] and t == r["meal_times"][-1]),
                              "alcohol": bool(r["alc"] and t == r["meal_times"][-1])}})
            if had:
                db.add_attack(uid, ds, severity=int(rng.integers(1, 4)), source="live",
                              meds=[{"name": "sumatriptan", "type": "triptan"}] if rng.random() < 0.6 else [])
        elif had and rng.random() < 0.75:  # tells us the next day
            db.add_attack(uid, ds, severity=int(rng.integers(1, 4)), source="backfill")
        elif not had and rng.random() < 0.3:
            db.upsert_day(uid, ds, {}, status="backfilled", no_attack=1)
        if has_sensor:
            rows = []
            for h in range(0, 24, 3):
                ac_now = r["indoor_ac"] and 9 <= h <= 18
                t = (21.5 if ac_now else float(wt[i][h // 3])) + rng.normal(0, 0.6)
                rows.append((f"{d.isoformat()}T{h:02d}:00:00", round(t, 1), None, "sensor"))
            db.put_indoor(uid, rows)
    return uid
