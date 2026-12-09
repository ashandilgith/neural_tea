"""Personal trigger finder: a case-crossover design within one person.

For every migraine that started on day a, the "case" is day a-1 (what happened the day before).
It is compared with "control" days from the same person on the same weekday, 1 to 8 weeks before
or after. A control day counts only if it was logged, its own next day was confirmed migraine-free,
and it wasn't an attack day. Because each person is compared with themselves, anything about them
that doesn't change (genes, age, job) cancels out.

Each factor gets a Mantel-Haenszel odds ratio across the matched sets with a bootstrap interval.
Checks for things that are really early signs rather than causes:
  * prodrome items are reported as "early signs", never as triggers;
  * if chocolate eaten before attacks mostly came with logged cravings, it is labelled a craving.
(A joint conditional-logistic version was tested on the synthetic cohort and did worse with
~20 attacks per person: the ridge split credit between correlated factors. Revisit with more data.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import LABELS

FACTORS = ["short_sleep", "letdown", "high_stress", "long_fast", "alcohol2", "pressure_drop", "ac_cold",
           "caf_withdrawal", "aged_food", "peri_tomorrow", "exercise", "chocolate"]
EARLY_SIGNS = ["pro_yawning", "pro_cravings", "pro_neck", "pro_tired", "pro_light", "pro_focus"]
CONTROL_OFFSETS = [k for w in range(1, 9) for k in (-7 * w, 7 * w)]  # same weekday, up to 8 weeks away


def _mh(sets: list[tuple[float, np.ndarray]]) -> float:
    num = den = 0.0
    for e, c in sets:
        n = len(c) + 1
        num += e * (len(c) - c.sum()) / n
        den += (1 - e) * c.sum() / n
    return (num + 0.25) / (den + 0.25)


def find_triggers(frame: pd.DataFrame, min_attacks: int = 5, n_boot: int = 300, seed: int = 0) -> dict:
    f = frame
    y = f["y"].to_numpy()
    logged = f["logged"].to_numpy() == 1
    att_today = f["days_since_attack"].to_numpy() == 0
    cases = []
    for i in np.where(y == 1)[0]:
        if not logged[i]:
            continue
        ctrl = [i + k for k in CONTROL_OFFSETS
                if 0 <= i + k < len(f) and y[i + k] == 0 and logged[i + k] and not att_today[i + k]]
        if len(ctrl) >= 2:
            cases.append((i, np.array(ctrl)))
    out: dict = {"n_attacks": int((y == 1).sum()), "n_sets": len(cases), "factors": [], "early_signs": [],
                 "never_seen": []}
    if len(cases) < min_attacks:
        out["status"] = f"need {min_attacks} logged days before a migraine (have {len(cases)})"
        return out
    rng = np.random.default_rng(seed)
    boot_idx = [rng.integers(0, len(cases), len(cases)) for _ in range(n_boot)]
    case_rows = [i for i, _ in cases]

    for col in FACTORS + EARLY_SIGNS:
        x = f[col].fillna(0.0).to_numpy(dtype=float)
        sets = [(x[i], x[c]) for i, c in cases]
        n_case = int(sum(e for e, _ in sets))
        if n_case + sum(c.sum() for _, c in sets) < 2:
            if col in FACTORS:
                out["never_seen"].append(LABELS.get(col, col))
            continue
        or_ = _mh(sets)
        boots = np.array([_mh([sets[k] for k in b]) for b in boot_idx])
        lo, hi = np.percentile(boots, [10, 90])  # 80% interval: a nudge for the person, not a clinical claim
        row = dict(factor=col, or_=round(or_, 2), lo=round(float(lo), 2), hi=round(float(hi), 2),
                   times_before=n_case, before_attacks=round(n_case / len(sets), 2),
                   other_days=round(float(np.mean(np.concatenate([c for _, c in sets]))), 2))
        if col in EARLY_SIGNS:
            row["factor"] = col[4:]
            row["verdict"] = "early sign" if lo > 1.2 and n_case >= 3 else "not a clear sign"
            out["early_signs"].append(row)
            continue
        if col == "exercise":
            verdict = "seems to help" if hi < 1 else "no clear effect"
        elif n_case < 3:
            verdict = "possible, needs more data" if or_ > 1.3 else "probably not"
        elif lo > 1.5:
            verdict = "strong suspect"
        elif lo > 1.1:
            verdict = "likely"
        elif or_ > 1.3:
            verdict = "possible, needs more data"
        else:
            verdict = "probably not"
        note = None
        if col == "chocolate":
            pre = f.iloc[case_rows]
            pre = pre[pre["chocolate"] == 1]
            if len(pre) >= 2 and pre["pro_cravings"].fillna(0).mean() >= 0.5:
                note = "mostly eaten alongside cravings, which are an early sign of the attack"
                if verdict in ("strong suspect", "likely", "possible, needs more data"):
                    verdict = "likely a craving, not a cause"
        row.update(label=LABELS.get(col, col), verdict=verdict, note=note)
        out["factors"].append(row)
    rank = {"strong suspect": 0, "likely": 1, "possible, needs more data": 2, "likely a craving, not a cause": 3,
            "seems to help": 4, "no clear effect": 5, "probably not": 6}
    out["factors"].sort(key=lambda r: (rank.get(r["verdict"], 9), -r["or_"]))
    out["early_signs"].sort(key=lambda r: -r["or_"])
    out["status"] = "ok"
    return out
