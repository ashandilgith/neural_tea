# ML plan

The prototype uses **no trained model**: Claude only turns speech into structured data, and the risk and trigger views are transparent rules. Models come in once there is data. There are three different jobs, so the plan uses several models.

## 1. Forecasting: "will I get a migraine tomorrow?"

**Phase A: one gradient-boosted model trained on all users (XGBoost / LightGBM)**
One row per user per day; the label is an attack today or tomorrow.

Features:
- Recent history: attack count and mean severity over the last 7 and 30 days, days since the last attack
- Cycle: cycle day encoded as sin/cos, a perimenstrual flag
- Sleep: hours and quality, difference from the person's 14-day median
- Stress: level and change since yesterday (the let-down effect)
- Lifestyle: missed meal, caffeine compared with the person's usual, alcohol over the last 24–48 h
- Early signs logged today
- Later: weather changes (pressure change over 24 h), smartwatch data (resting heart rate, HRV, skin temperature, sleep stages) compared with the person's baseline

Why this model: Nerivio's 53k-user study found a customized XGBoost model performed best (AUC 0.89). The most useful feature was the 30-day average headache severity.

**Phase B: personalization**
- A hierarchical (mixed-effects) logistic model, or the shared GBM plus per-user features and per-user calibration (Platt or isotonic). New users start from population estimates that adjust as their own data comes in.

**Phase C: time-series and deep models**
- LSTM, temporal fusion transformer or a time-series foundation model, mainly once dense smartwatch streams exist. The NorHead 2026 study reached an AUC of 0.84 for the next day and 0.76 for up to three days ahead.
- Alternative: a discrete-time hazard (survival) model, which gives the chance an attack starts given the days since the last one and today's state.

## 2. Personal triggers (a cause-and-effect question, not a prediction one)

- Don't use a forecasting model's feature-importance ranking.
- Use a **case-crossover design**: compare the 24–48 h before each attack with the same person's attack-free periods, using conditional logistic regression, or a Bayesian per-person model with population priors that reports how certain each result is.
- Separate early signs from triggers by timing: if a factor (light sensitivity, cravings) appears on the day of an attack but not the day before, it's more likely an early sign.
- Show uncertainty ("needs 2 more weeks") rather than overconfident claims.

## 3. Early-sign detection from smartwatches

- Anomaly detection against each person's own rolling baseline (resting heart rate, HRV, skin temperature, sleep).
- The aim is earlier treatment, not just a prediction.

## Evaluation rules

- Split data by time for each user, never randomly by day.
- The model must beat the "recent attack frequency" baseline, which explains much of the reported accuracy in published studies.
- Report calibration (Brier score, reliability plots) as well as AUC; precision on high-risk days matters for trust.
- Leakage: early signs and medication are often logged on the attack day itself, so use only information timestamped before the prediction time.
- Measure whether acting on forecasts actually works: fewer migraine days, earlier treatment, and anxiety between attacks (MIBS-4).
