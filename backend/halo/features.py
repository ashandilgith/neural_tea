"""Turn one person's raw records into a daily feature table and labels.

Row d holds what is known by the end of day d (plus tomorrow's weather forecast, which the app can
fetch in advance). The label for row d is: did a migraine start on day d+1?

Labels with missing days:
  * an attack record with onset d+1 (live or backfilled)  -> 1
  * day d+1 confirmed migraine-free (logged, or told later) -> 0
  * otherwise unknown -> NaN. People rarely log during an attack, so unknown days are NOT treated
    as migraine-free. The trainer either drops them or uses a soft label (see model/population.py).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .db import DB

PRODROME = ["yawning", "cravings", "neck", "tired", "light", "focus"]

POP_FEATURES = [
    # history
    "attacks_7d", "attacks_30d", "sev_30d", "days_since_attack", "logged",
    # cycle
    "has_cycle", "cyc_sin", "cyc_cos", "peri_tomorrow",
    # sleep and stress
    "sleep_hrs", "sleep_dev", "short_sleep", "stress", "stress_delta", "letdown", "high_stress",
    # intake
    "caffeine", "caf_dev", "caf_withdrawal", "alcohol", "alcohol2",
    "meal_count", "max_gap_hrs", "long_fast", "first_meal_hr", "aged_food", "chocolate",
    # activity
    "exercise",
    # early signs
    "prodrome_n", *[f"pro_{p}" for p in PRODROME],
    # weather (tomorrow's forecast vs today) and indoor climate
    "p_change", "p_drop", "pressure_drop", "temp_mean", "humidity_mean",
    "indoor_mean", "ac_gap", "ac_cold",
    # calendar and static
    "weekend_tomorrow", "onboard_mmd", "on_preventive",
]

# Small, readable set the personal model learns weights for (all 0/1).
PERSONAL_FEATURES = [
    "short_sleep", "letdown", "high_stress", "long_fast", "alcohol2", "pressure_drop",
    "ac_cold", "caf_withdrawal", "aged_food", "peri_tomorrow", "exercise", "prodrome_any", "chocolate",
]

LABELS = {
    "short_sleep": "Short sleep", "letdown": "Stress let-down", "high_stress": "High stress",
    "long_fast": "Long gap between meals", "alcohol2": "2+ drinks", "pressure_drop": "Pressure drop",
    "ac_cold": "Cold air-con vs outside", "caf_withdrawal": "Missed usual coffee", "aged_food": "Aged or cured food",
    "peri_tomorrow": "Period window", "exercise": "Exercise", "prodrome_any": "Early warning signs",
    "chocolate": "Chocolate",
}


def _d(s: str) -> date:
    return date.fromisoformat(s[:10])


def _hours(t: str | None) -> float | None:
    if not t:
        return None
    try:
        h, m = t.split(":")[:2]
        return int(h) + int(m) / 60
    except ValueError:
        return None


def cycle_starts(profile: dict, days: list[dict]) -> list[date]:
    starts = set()
    if profile.get("last_period_start"):
        starts.add(_d(profile["last_period_start"]))
    period_days = sorted(_d(r["date"]) for r in days if r.get("period"))
    prev = None
    for d in period_days:
        if prev is None or (d - prev).days > 10:
            if not any(abs((d - s).days) <= 7 for s in starts):
                starts.add(d)
        prev = d
    return sorted(starts)


def cycle_day(d: date, starts: list[date], length: int) -> int | None:
    if not starts:
        return None
    before = [s for s in starts if s <= d]
    ref = before[-1] if before else starts[0]
    return ((d - ref).days % length) + 1


def build_frame(db: DB, uid: str, end: date | None = None, start: date | None = None) -> pd.DataFrame:
    """Daily rows from the first record (or start) to `end` (default today) with features and label `y`."""
    user = db.get_user(uid)
    if user is None:
        raise KeyError(uid)
    # onboarding answers can be "skip": treat those as not given
    prof = {k: v for k, v in user["profile"].items() if not k.startswith("_") and v != "skip"}
    days = db.days(uid)
    attacks = db.attacks(uid)
    meals = db.meals(uid)
    end = end or date.today()
    first = min([_d(r["date"]) for r in days] + [_d(a["onset_date"]) for a in attacks] + [end])
    start = start or first
    idx = pd.date_range(start, end, freq="D")
    n = len(idx)
    f = pd.DataFrame(index=idx)
    dayrec = {r["date"]: r for r in days}

    # ---- labels ----
    today_iso = date.today().isoformat()
    onset = {a["onset_date"]: a for a in attacks}
    y = np.full(n, np.nan)
    for i, ts in enumerate(idx):
        nxt = (ts + pd.Timedelta(days=1)).date().isoformat()
        if nxt in onset:
            y[i] = 1
        elif dayrec.get(nxt, {}).get("no_attack") == 1:
            y[i] = 0
        elif dayrec.get(nxt, {}).get("status") == "logged" and nxt < today_iso:
            # they checked in that day and never mentioned a migraine; people rarely log during one
            y[i] = 0
    f["y"] = y

    # ---- history (attacks known up to and including day d) ----
    att_day = np.array([1.0 if ts.date().isoformat() in onset else 0.0 for ts in idx])
    sev = np.array([float(onset[ts.date().isoformat()].get("severity") or 2) if ts.date().isoformat() in onset
                    else np.nan for ts in idx])
    s_att = pd.Series(att_day, index=idx)
    f["attacks_7d"] = s_att.rolling(7, min_periods=1).sum()
    f["attacks_30d"] = s_att.rolling(30, min_periods=1).sum()
    f["sev_30d"] = pd.Series(sev, index=idx).rolling(30, min_periods=1).mean().fillna(0)
    last, since = -999, []
    for i in range(n):
        if att_day[i]:
            last = i
        since.append(min(60, i - last) if last > -999 else 60)
    f["days_since_attack"] = since

    # ---- daily log fields ----
    def col(key, default=np.nan):
        return np.array([dayrec.get(ts.date().isoformat(), {}).get(key, default) for ts in idx], dtype=float)

    logged = np.array([1.0 if dayrec.get(ts.date().isoformat(), {}).get("status") == "logged" else 0.0 for ts in idx])
    f["logged"] = logged
    sleep = col("sleep_hrs")
    base_sleep = pd.Series(sleep, index=idx).rolling(14, min_periods=3).median().shift(1)
    base_sleep = base_sleep.fillna(prof.get("typical_sleep_hrs", 7.0))
    f["sleep_hrs"] = sleep
    f["sleep_dev"] = sleep - base_sleep.values
    f["short_sleep"] = np.where(np.isnan(sleep), np.nan, (f["sleep_dev"] < -1.2) | (sleep < 5.5)).astype(float)
    sq = col("sleep_q")  # optional 1-5 quality overrides when hours are missing
    f.loc[np.isnan(sleep) & ~np.isnan(sq), "short_sleep"] = (sq[np.isnan(sleep) & ~np.isnan(sq)] <= 2).astype(float)

    stress = col("stress")
    prev = np.r_[np.nan, stress[:-1]]
    f["stress"] = stress
    f["stress_delta"] = stress - prev
    f["letdown"] = np.where(np.isnan(stress) | np.isnan(prev), np.nan, (prev >= 2) & (stress <= 1)).astype(float)
    f["high_stress"] = np.where(np.isnan(stress), np.nan, stress >= 2).astype(float)

    caf = col("caffeine")
    base_caf = pd.Series(caf, index=idx).rolling(21, min_periods=5).median().shift(1)
    base_caf = base_caf.fillna(prof.get("typical_caffeine_cups", 1)).values
    f["caffeine"] = caf
    f["caf_dev"] = caf - base_caf
    f["caf_withdrawal"] = np.where(np.isnan(caf), np.nan, (base_caf >= 2) & (caf == 0)).astype(float)
    alc = col("alcohol")
    f["alcohol"] = alc
    f["alcohol2"] = np.where(np.isnan(alc), np.nan, alc >= 2).astype(float)
    ex = col("exercise")
    f["exercise"] = ex

    pro_lists = [dayrec.get(ts.date().isoformat(), {}).get("prodrome", []) or [] for ts in idx]
    for p in PRODROME:
        f[f"pro_{p}"] = [1.0 if p in pl else (0.0 if logged[i] else np.nan) for i, pl in enumerate(pro_lists)]
    f["prodrome_n"] = [len(pl) if logged[i] else np.nan for i, pl in enumerate(pro_lists)]
    f["prodrome_any"] = (f["prodrome_n"] > 0).astype(float).where(~f["prodrome_n"].isna())

    # ---- meals (photos, voice or taps) ----
    by_day: dict[str, list[dict]] = {}
    for m in meals:
        by_day.setdefault(m["date"], []).append(m)
    mc, gap, first_hr, aged, choc = [], [], [], [], []
    for i, ts in enumerate(idx):
        ms = by_day.get(ts.date().isoformat(), [])
        skipped = dayrec.get(ts.date().isoformat(), {}).get("skipped_meal")
        if not ms:
            mc.append(np.nan if not logged[i] else (np.nan if skipped is None else 1.0))
            gap.append(12.0 if skipped else np.nan)
            first_hr.append(np.nan); aged.append(np.nan if not logged[i] else 0.0); choc.append(aged[-1])
            continue
        hrs = sorted(h for h in (_hours(m.get("time")) for m in ms) if h is not None)
        mc.append(float(len(ms)))
        gap.append(float(np.max(np.diff(hrs))) if len(hrs) >= 2 else 12.0)
        first_hr.append(hrs[0] if hrs else np.nan)
        flags = [m.get("analysis", {}).get("flags", {}) for m in ms]
        aged.append(float(any(fl.get("aged_cheese") or fl.get("processed_meat") for fl in flags)))
        choc.append(float(any(fl.get("chocolate") for fl in flags)))
    f["meal_count"] = mc
    f["max_gap_hrs"] = gap
    f["long_fast"] = np.where(np.isnan(f["max_gap_hrs"]), np.nan, f["max_gap_hrs"] >= 7).astype(float)
    sk = col("skipped_meal")
    f.loc[(sk == 1), "long_fast"] = 1.0
    f["first_meal_hr"] = first_hr
    f["aged_food"] = aged
    f["chocolate"] = choc

    # ---- cycle ----
    starts = cycle_starts(prof, days)
    L = int(prof.get("cycle_len") or 28)
    has_cycle = bool(prof.get("has_cycle")) and bool(starts)
    f["has_cycle"] = float(has_cycle)
    cd = [cycle_day(ts.date(), starts, L) if has_cycle else None for ts in idx]
    cdt = [cycle_day(ts.date() + timedelta(days=1), starts, L) if has_cycle else None for ts in idx]
    f["cyc_sin"] = [np.sin(2 * np.pi * (c - 1) / L) if c else np.nan for c in cd]
    f["cyc_cos"] = [np.cos(2 * np.pi * (c - 1) / L) if c else np.nan for c in cd]
    f["peri_tomorrow"] = [float(c <= 3 or c >= L - 1) if c else 0.0 for c in cdt]

    # ---- weather: today's mean vs tomorrow's forecast ----
    w = pd.DataFrame(db.weather(uid))
    if len(w):
        w["ts"] = pd.to_datetime(w["ts"]); w = w.set_index("ts").sort_index()
        daily = w.resample("D").agg({"pressure_hpa": ["mean", "min"], "temp_c": "mean", "humidity": "mean"})
        daily.columns = ["p_mean", "p_min", "t_mean", "h_mean"]
        daily = daily.reindex(idx.union(idx + pd.Timedelta(days=1)))
        p_change = (daily["p_min"].shift(-1) - daily["p_mean"]).reindex(idx)
        f["p_change"] = p_change.values
        drop = w["pressure_hpa"].diff(periods=8 if len(w) > 8 else 1)  # ~24h when 3-hourly
        f["p_drop"] = drop.resample("D").min().reindex(idx).values
        f["pressure_drop"] = np.where(np.isnan(f["p_change"]), np.nan, f["p_change"] <= -5).astype(float)
        f["temp_mean"] = daily["t_mean"].reindex(idx).values
        f["humidity_mean"] = daily["h_mean"].reindex(idx).values
        day_out = w.between_time("09:00", "18:00")["temp_c"].resample("D").mean().reindex(idx)
    else:
        for c in ("p_change", "p_drop", "pressure_drop", "temp_mean", "humidity_mean"):
            f[c] = np.nan
        day_out = pd.Series(np.nan, index=idx)

    # ---- indoor climate: sensor if present, else the person's "I was in AC" answer ----
    ind = pd.DataFrame(db.indoor(uid))
    if len(ind):
        ind["ts"] = pd.to_datetime(ind["ts"]); ind = ind.set_index("ts").sort_index()
        f["indoor_mean"] = ind["temp_c"].resample("D").mean().reindex(idx).values
        day_in = ind.between_time("09:00", "18:00")["temp_c"].resample("D").mean().reindex(idx)
        f["ac_gap"] = (day_out - day_in).values
        f["ac_cold"] = np.where(np.isnan(f["ac_gap"]), np.nan, f["ac_gap"] > 6).astype(float)
    else:
        f["indoor_mean"] = np.nan
        f["ac_gap"] = np.nan
        in_ac = col("in_ac")
        hot = day_out.values > 27
        f["ac_cold"] = np.where(np.isnan(in_ac), np.nan, (in_ac == 1) & hot).astype(float)

    # ---- calendar and static ----
    f["weekend_tomorrow"] = [float((ts + pd.Timedelta(days=1)).weekday() >= 5) for ts in idx]
    f["onboard_mmd"] = float(prof.get("migraine_days_per_month") or np.nan)
    f["on_preventive"] = float(bool(prof.get("on_preventive")))
    f["user_id"] = uid
    return f


def personal_matrix(frame: pd.DataFrame) -> np.ndarray:
    """0/1 matrix for the personal model; unknown counts as 'not exposed'."""
    return frame[PERSONAL_FEATURES].fillna(0.0).to_numpy(dtype=float)
