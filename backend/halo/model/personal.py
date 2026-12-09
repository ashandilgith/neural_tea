"""Per-person model: Bayesian logistic regression on top of the population model.

    logit P(attack tomorrow) = offset + b0 + sum_j beta_j * x_j

  * offset   = the population model's logit for that day (or the onboarding base rate at cold start)
  * b0, beta = this person's deviations, with a Gaussian prior centred on the onboarding answers

The prior's strength fades as real days accumulate:
    precision(n) = lam_min + lam_0 * h / (h + n)
where n is the number of days with a known outcome and h is HALO_PRIOR_HALF_DAYS (default 30).
After h logged days the onboarding answers count half as much; after a few months they barely matter.
This is the same as treating the onboarding as pseudo-observations whose weight decays with use.
Recent days also weigh more than old ones (half-life 180 days), so the model follows changes such
as a new preventive drug.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from ..features import PERSONAL_FEATURES


def _sig(x):
    return 1 / (1 + np.exp(-x))


@dataclass
class PersonalModel:
    mu: dict[str, float]                 # prior means from onboarding
    base_logit: float                    # onboarding base rate (cold-start offset)
    half_days: float = 30.0
    lam0: float = 8.0                    # prior precision at day 0 (sd ~0.35)
    lam_min: float = 0.5                 # floor (sd ~1.4), keeps estimates sane with rare factors
    recency_half_life: float = 180.0
    coef: np.ndarray = field(default=None)  # type: ignore[assignment]
    b0: float = 0.0
    n_days: int = 0

    def prior_weight(self, n: int | None = None) -> float:
        """Share of the starting prior strength still in force (1 at day 0)."""
        n = self.n_days if n is None else n
        return self.half_days / (self.half_days + n)

    def _lam(self, n: int) -> float:
        return self.lam_min + self.lam0 * self.prior_weight(n)

    def fit(self, X: np.ndarray, y: np.ndarray, offset: np.ndarray | None, age_days: np.ndarray | None = None,
            sample_weight: np.ndarray | None = None) -> "PersonalModel":
        mu = np.array([self.mu.get(k, 0.0) for k in PERSONAL_FEATURES])
        self.n_days = int(len(y) if sample_weight is None else np.sum(sample_weight))
        if len(y) == 0:
            self.coef, self.b0 = mu.copy(), 0.0
            return self
        off = np.full(len(y), self.base_logit) if offset is None else offset
        w = np.ones(len(y)) if sample_weight is None else sample_weight
        if age_days is not None:
            w = w * 0.5 ** (age_days / self.recency_half_life)
        lam = self._lam(self.n_days)
        lam_b0 = lam / 2

        def loss(theta):
            b0, b = theta[0], theta[1:]
            z = off + b0 + X @ b
            p = _sig(z)
            ll = np.sum(w * (y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)))
            pen = 0.5 * lam * np.sum((b - mu) ** 2) + 0.5 * lam_b0 * b0 ** 2
            g_z = w * (p - y)
            grad = np.r_[np.sum(g_z) + lam_b0 * b0, X.T @ g_z + lam * (b - mu)]
            return -ll + pen, grad

        res = minimize(loss, np.r_[0.0, mu], jac=True, method="L-BFGS-B")
        self.b0, self.coef = float(res.x[0]), res.x[1:]
        return self

    def predict_logit(self, X: np.ndarray, offset: np.ndarray | None) -> np.ndarray:
        coef = self.coef if self.coef is not None else np.array([self.mu.get(k, 0.0) for k in PERSONAL_FEATURES])
        off = np.full(len(X), self.base_logit) if offset is None else offset
        return off + self.b0 + X @ coef

    def predict_proba(self, X: np.ndarray, offset: np.ndarray | None) -> np.ndarray:
        return _sig(self.predict_logit(X, offset))

    def weights(self) -> dict[str, float]:
        coef = self.coef if self.coef is not None else np.array([self.mu.get(k, 0.0) for k in PERSONAL_FEATURES])
        return dict(zip(PERSONAL_FEATURES, map(float, coef)))
