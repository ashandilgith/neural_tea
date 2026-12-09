"""Glue: build features, apply population + personal models, explain the result in plain words."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import settings
from ..db import DB
from ..features import LABELS, PERSONAL_FEATURES, build_frame, personal_matrix
from .personal import PersonalModel
from .population import PopulationModel, expand_soft_labels
from .priors import onboarding_prior
from .triggers import find_triggers


def level(p: float) -> str:
    return "clear" if p < 0.15 else "cloudy" if p < 0.35 else "stormy"


class Forecaster:
    def __init__(self, db: DB, population: PopulationModel | None = None):
        self.db = db
        self.pop = population
        path = Path(settings.model_dir) / "population.pkl"
        if self.pop is None and path.exists():
            self.pop = PopulationModel.load(path)

    def personal(self, uid: str, frame: pd.DataFrame, upto: date | None = None) -> PersonalModel:
        """Fit this person's model on rows before `upto` (default: all rows with a known outcome)."""
        prof = self.db.get_user(uid)["profile"]
        prior = onboarding_prior(prof)
        m = PersonalModel(mu=prior["mu"], base_logit=prior["base_logit"], half_days=settings.prior_half_days)
        hist = frame if upto is None else frame[frame.index < pd.Timestamp(upto)]
        # rows whose label day (d+1) is already in the past
        hist = hist[hist.index < pd.Timestamp(upto or date.today())]
        rows, y, w = expand_soft_labels(hist, settings.missing_policy)
        if len(rows) == 0:
            return m.fit(np.zeros((0, len(PERSONAL_FEATURES))), np.zeros(0), None)
        off = self.pop.predict_logit(rows) if self.pop else None
        age = (rows.index.max() - rows.index).days.to_numpy().astype(float)
        return m.fit(personal_matrix(rows), y, off, age_days=age, sample_weight=w)

    def forecast(self, uid: str, for_date: date | None = None, save: bool = True) -> dict:
        """Chance a migraine starts on `for_date` (default tomorrow), with reasons."""
        for_date = for_date or date.today() + timedelta(days=1)
        d = for_date - timedelta(days=1)
        frame = build_frame(self.db, uid, end=d)
        model = self.personal(uid, frame, upto=d)
        row = frame.loc[[pd.Timestamp(d)]]
        off = self.pop.predict_logit(row) if self.pop else None
        p_pop = float(1 / (1 + np.exp(-off[0]))) if off is not None else None
        p = float(model.predict_proba(personal_matrix(row), off)[0])
        x = row[PERSONAL_FEATURES].fillna(0).iloc[0]
        w = model.weights()
        avg = self.pop.avg_effects if self.pop else {}
        reasons = sorted(
            [{"factor": k, "label": LABELS[k], "effect": round(w[k] + avg.get(k, 0.0), 2)}
             for k in PERSONAL_FEATURES if x[k] > 0 and w[k] + avg.get(k, 0.0) > 0.1],
            key=lambda r: -r["effect"])
        protect = [LABELS[k] for k in PERSONAL_FEATURES if x[k] > 0 and w[k] + avg.get(k, 0.0) < -0.1]
        out = {"for_date": for_date.isoformat(), "p": round(p, 3), "level": level(p),
               "p_population": None if p_pop is None else round(p_pop, 3),
               "reasons": reasons[:4], "helping": protect,
               "onboarding_weight": round(model.prior_weight(), 2), "days_learned_from": model.n_days,
               "recent_attacks_30d": int(row["attacks_30d"].iloc[0])}
        if save:
            self.db.save_prediction(uid, out["for_date"], p, p_pop, out)
        return out

    def triggers(self, uid: str) -> dict:
        return find_triggers(build_frame(self.db, uid))


def build_population_table(db: DB, uids: list[str] | None = None, end: date | None = None) -> pd.DataFrame:
    frames = [build_frame(db, u, end=end) for u in (uids or db.list_users())]
    return pd.concat(frames)
