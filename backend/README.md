# Halo backend

Python service behind the Halo app: a conversation harness on a cloud language model, meal-photo
analysis, weather and indoor-climate inputs, and the forecasting and trigger models.

```
person speaks / types / sends a meal photo
        │
        ▼
  /chat, /chat/photo, /voice ──► red-flag check ──► Harness (onboarding | daily)
                                                    │  cloud model + tools (save_profile, log_day,
                                                    │  log_attack, log_meal, get_forecast)
                                                    ▼
                                              SQLite / Postgres
                                                    │
 Open-Meteo weather ─┐                              ▼
 indoor sensors ─────┼──────────────► features.py (one row per person per day)
 meal photo flags ───┘                              │
                                                    ▼
                      population GBM (all users)  ──►  personal Bayesian layer (per person,
                                                        prior from onboarding that fades)
                                                    │
                                     /forecast  ◄───┤
                                     /triggers  ◄── case-crossover within each person
```

## Quick start

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env          # add OPENAI_API_KEY (or ANTHROPIC_API_KEY) and HALO_ADMIN_TOKEN
python -m scripts.train_population --synthetic 300   # bootstrap model until real users exist
uvicorn halo.api:app --reload
python -m pytest -q tests     # 25 tests, run offline with a scripted model
python -m scripts.evaluate_synthetic                 # full simulated evaluation (~30 s)
```

Open http://localhost:8000 for the app and http://localhost:8000/admin for the dashboard.
With no key set, the server falls back to scripted replies (`HALO_LLM=fake`).

**Model provider.** `HALO_LLM=auto` uses OpenAI when `OPENAI_API_KEY` is set (Chat Completions, called directly over
HTTP, tools included), otherwise Anthropic when `ANTHROPIC_API_KEY` is set. Both use one internal message format
(`halo/llm/base.py`), so switching is just a setting. `OPENAI_BASE_URL` points it at any compatible endpoint.

**Token dashboard.** Every model call (chat, onboarding, meal photo) is written to `llm_usage` with the user, model,
purpose, input and output tokens, and estimated cost. `/admin` shows totals, tokens per day, a sortable per-user
table (messages, days logged, migraines, photos, tokens, today's use, cost, last active), a breakdown by model and
purpose, and testers' feedback. It shows no diary or chat content. Costs appear for models priced in `HALO_PRICES`.
`HALO_USER_DAILY_TOKENS` caps each user per day; when a user hits it, chat pauses but taps still save.

## How the pieces fit

**Onboarding (first conversation).** The harness collects baseline facts first (the x side): city, for
weather; cycle; usual sleep and caffeine; air-con; whether there's a room sensor. It asks about outcome
history (the y side) only where the model needs it: a rough number of migraine days a month, which sets
the starting rate. "Not sure" is fine and falls back to a typical value. Self-reported triggers are
saved with how sure the person sounded.

**Onboarding fades as real data arrives.** The personal model is a Bayesian logistic regression
whose prior comes from onboarding. Its strength is `lam_min + lam_0 · h/(h+n)`, where n is the number of
days with a known outcome and h = `HALO_PRIOR_HALF_DAYS` (default 30). Onboarding counts fully on day
one, half after 30 logged days and about 10% after nine months. Self-reported triggers are also
shrunk by half from the start, because many are early symptoms rather than causes.

**Days without a log.** People rarely log during an attack, so an unlogged day is never treated as
migraine-free. The label for day d (a migraine starting on d+1) is 1 if there's an attack record
(live, or told the next day), 0 if d+1 was confirmed migraine-free, and otherwise unknown. The
`soft` policy turns each unknown day into a weighted y=1 / y=0 pair, using how often unlogged days later
turned out to be attacks; `exclude` drops them. In daily chat, the harness lists the last 7 unknown days
so Halo asks "did you have a migraine on Tuesday?" before anything else.

**Meal photos.** These go to the cloud vision model, which returns items, ingredients and flags (aged
cheese, processed meat, chocolate, MSG, alcohol, caffeine, and more). The meal time comes from the
photo's EXIF data, a clock visible in the picture, or the upload time. Meal times also give the longest
gap between meals, one of the better-supported triggers.

**Weather and air-con.** Open-Meteo (free, no key) supplies hourly pressure, temperature and
humidity for the person's city. Features compare tomorrow's forecast pressure with today's. Indoor
readings (`POST /indoor` from a smart thermostat, Home Assistant or a Bluetooth sensor) are set
against the outdoor daytime temperature: a gap over 6 °C marks cold air-con on a hot day. Without
a sensor, the person's "I was in the AC all day" answer is used.

## Models

| Job | Model | Why |
|---|---|---|
| Forecast for everyone | `HistGradientBoostingClassifier` (LightGBM-style) + isotonic calibration on the latest 20% of dates | handles missing values, fast, strong on daily tabular data; swap for LightGBM or XGBoost later |
| Personalisation | Bayesian logistic regression on 13 readable factors, population logit as offset | works from day one, explains itself, onboarding fades smoothly |
| Personal triggers | Case-crossover: day before each attack vs same-weekday days 1–8 weeks either side, Mantel-Haenszel odds ratio + bootstrap | compares the person with themselves; a regression is the wrong tool for "what causes mine" |
| Early signs | Same design applied to prodrome symptoms | reported as warning signs, never as causes |

### Results on the simulated cohort (300 users × 180 days, 60 held out)

Forecasts are refitted every 14 days on past data only. AUC: higher is better. Brier score: lower is better.

| Model | Days 14–42 | Days 42–98 | Days 98+ |
|---|---|---|---|
| A. Recent-frequency baseline | 0.61 | 0.62 | 0.63 |
| B. Population GBM | 0.85 | 0.85 | 0.84 |
| C. B + personal layer, fading onboarding prior | 0.86 | 0.85 | 0.84 |
| D. B + personal layer, no onboarding | 0.85 | 0.85 | 0.84 |
| E. B + personal layer, onboarding never fades | 0.86 | 0.85 | 0.84 |
| F. Personal model only, no population model | 0.70 | 0.78 | 0.80 |

Trigger finder after 180 days: precision 0.60 and recall 0.29 for each person's hidden triggers.
Self-reported triggers at onboarding had precision 0.52. Chocolate (never a real trigger in the
simulation, but eaten during cravings before attacks) was wrongly flagged for 5 of 50 people.

**Read these with care.** The simulation is ours, so these numbers check the plumbing, not clinical
accuracy:
- The population model does most of the work. In this simulation, early signs logged the day before are
  very predictive, which flatters every model that uses them.
- The personal layer adds little here. Its value shows in the cold start (C beats D) and when the
  population model is missing (F). Tune `HALO_PRIOR_HALF_DAYS` on real users: E edges out C here only
  because simulated self-reports are fairly accurate.
- With about 20 migraines in 6 months, per-person trigger detection is low-powered. Show "needs more
  data" honestly rather than guessing.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/users` | create a user and start onboarding |
| POST | `/chat` | `{user_id, text}` → reply, saved items, mode |
| POST | `/chat/photo` | multipart `user_id`, `photo`, optional `text` |
| POST | `/voice` | server-side speech (only if `HALO_STT=openai`) |
| POST | `/indoor` | `{user_id, readings:[{ts, temp_c, humidity?}]}` |
| POST | `/weather/refresh/{user_id}` | pull weather; `?history_days=180` backfills |
| GET | `/forecast/{user_id}` | chance of a migraine tomorrow, level, reasons, onboarding weight |
| GET | `/triggers/{user_id}` | suspects, early signs, factors never seen |
| GET | `/days/{user_id}` | raw diary |
| PUT | `/days/{user_id}/{date}` | tap-to-log from the app: replaces that day's facts and migraine |
| POST | `/profile/{user_id}` | cycle settings from the app |
| POST | `/feedback` | `{user_id?, text, rating?}` from testers |
| GET | `/` | the app, pointed at this server |
| GET | `/admin`, `/admin/api/usage` | dashboard; API needs header `X-Admin-Token` |
| GET | `/health` | status, active provider and model |

## Before real users

- **Authentication:** right now a user is an ID stored in the browser, which is fine for a feedback MVP. For real users, derive `user_id` from a verified login token, not the request body.
- **Database:** move to Postgres with per-user row security. Encrypt health data at rest.
- **Privacy:** check the cloud model's data terms for health data (HIPAA / GDPR / Philippine Data
  Privacy Act). Store photos only if needed.
- **Regulation:** forecasts and trigger claims can make the app a medical device. Keep them framed as
  information, not treatment advice.
- **Retraining:** retrain the population model weekly. The personal layer refits at each forecast.
- **Weather history:** backfill weather for days logged before the city was known.
