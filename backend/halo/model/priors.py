"""Onboarding answers -> starting beliefs for the personal model.

The onboarding conversation collects baseline facts (the x side: cycle, usual sleep and caffeine,
location, air-con, preventive treatment) and, only when needed, outcome history (the y side: roughly
how many migraine days a month). These become a Gaussian prior on the personal model's weights.

Self-reported triggers are shrunk on purpose: research shows many "triggers" are really early
symptoms of an attack (craving chocolate, noticing light), and recall is biased toward blaming
something. So a confident "chocolate does it" only nudges the starting weight a little.
"""
from __future__ import annotations

import re

import numpy as np

from ..features import PERSONAL_FEATURES

# words people use -> personal feature
TRIGGER_MAP: list[tuple[str, dict[str, float]]] = [
    (r"sleep|tired|insomnia|late night", {"short_sleep": 1.0}),
    (r"stress|anxiet|work|exam", {"letdown": 0.6, "high_stress": 0.6}),
    (r"skip|meal|hungry|fast|not eating", {"long_fast": 1.0}),
    (r"alcohol|wine|beer|drink|liquor", {"alcohol2": 1.0}),
    (r"weather|pressure|storm|rain|barometric", {"pressure_drop": 1.0}),
    (r"air.?con|\bac\b|aircon|cold room|air conditioning", {"ac_cold": 1.0}),
    (r"caffeine|coffee|tea|withdrawal", {"caf_withdrawal": 1.0}),
    (r"cheese|cured|processed meat|salami|nitrate|msg|aged", {"aged_food": 1.0}),
    (r"period|menstru|hormon|cycle|pms", {"peri_tomorrow": 1.0}),
    (r"chocolate|cocoa", {"chocolate": 1.0}),
]

SHRINK = 0.5          # self-report reliability
MAX_PRIOR_EFFECT = 0.6  # log-odds above the population average for a fully confident report


def _logit(p: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return float(np.log(p / (1 - p)))


def onboarding_prior(profile: dict) -> dict:
    """Returns prior means for each personal feature and the person's starting daily onset rate."""
    mu = {k: 0.0 for k in PERSONAL_FEATURES}
    for item in profile.get("self_reported_triggers") or []:
        if isinstance(item, str):
            text, conf = item, 0.7
        else:
            text, conf = str(item.get("trigger", "")), float(item.get("confidence", 0.7))
        for pattern, targets in TRIGGER_MAP:
            if re.search(pattern, text.lower()):
                for feat, share in targets.items():
                    mu[feat] = max(mu[feat], SHRINK * conf * share * MAX_PRIOR_EFFECT * 2)
    if profile.get("has_cycle") is not True:
        mu["peri_tomorrow"] = 0.0
    # y side only if given; "skip" or "not sure" falls back to a typical episodic value
    try:
        mmd = float(profile.get("migraine_days_per_month"))
    except (TypeError, ValueError):
        mmd = 4.0
    rate = mmd / 30.0
    rate = min(max(rate * 0.85, 0.01), 0.7)  # onset days are a bit fewer than migraine days
    return {"mu": mu, "base_rate": rate, "base_logit": _logit(rate)}
