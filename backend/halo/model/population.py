"""Model shared by all users: gradient-boosted trees on daily features, then calibrated.

HistGradientBoosting is scikit-learn's LightGBM-style model: handles missing values natively,
fast on hundreds of thousands of rows. Swap for LightGBM/XGBoost later with the same interface.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ..features import PERSONAL_FEATURES, POP_FEATURES


def expand_soft_labels(df: pd.DataFrame, policy: str = "soft", q: float | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Rows with unknown labels: drop them ('exclude') or split each into a y=1 row with weight q and a
    y=0 row with weight 1-q ('soft'). q defaults to how often unlogged days later turned out to be attacks."""
    known = df[~df["y"].isna()]
    if policy != "soft":
        return known, known["y"].to_numpy(), np.ones(len(known))
    unk = df[df["y"].isna()]
    if q is None:
        unlogged_known = known[known["logged"] == 0]
        q = float(unlogged_known["y"].mean()) if len(unlogged_known) > 30 else 0.3
    parts = [known, unk, unk]
    y = np.r_[known["y"].to_numpy(), np.ones(len(unk)), np.zeros(len(unk))]
    w = np.r_[np.ones(len(known)), np.full(len(unk), q), np.full(len(unk), 1 - q)]
    return pd.concat(parts), y, w


class PopulationModel:
    def __init__(self, features: list[str] | None = None):
        self.features = features or list(POP_FEATURES)
        self.gbm = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=0)
        self.iso: IsotonicRegression | None = None
        self.avg_effects: dict[str, float] = {}
        self.base_rate: float = 0.1

    def fit(self, df: pd.DataFrame, policy: str = "soft") -> "PopulationModel":
        """Train on earlier dates, calibrate on the latest 20% of dates."""
        df = df.sort_index()
        cut = df.index.unique().sort_values()[int(len(df.index.unique()) * 0.8)]
        tr, cal = df[df.index < cut], df[df.index >= cut]
        Xy, y, w = expand_soft_labels(tr, policy)
        self.gbm.fit(Xy[self.features], y, sample_weight=w)
        calk = cal[~cal["y"].isna()]
        raw = self.gbm.predict_proba(calk[self.features])[:, 1]
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=0.95).fit(raw, calk["y"])
        known = df[~df["y"].isna()]
        self.base_rate = float(known["y"].mean())
        # average effect of each personal factor, used to explain forecasts in plain words
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(known[PERSONAL_FEATURES].fillna(0), known["y"])
        self.avg_effects = dict(zip(PERSONAL_FEATURES, map(float, lr.coef_[0])))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.gbm.predict_proba(df[self.features])[:, 1]
        return self.iso.predict(raw) if self.iso is not None else raw

    def predict_logit(self, df: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.predict_proba(df), 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "PopulationModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)
