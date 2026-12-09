# Halo — voice-first migraine diary

A mobile-first web app where people with migraine **talk instead of type**. A voice companion turns what they say into a structured daily log (sleep, stress, meals, caffeine, alcohol, screens, exercise, cycle, early signs, attacks, medication), then shows:

- **Brain weather** — today's risk (clear / cloudy / stormy) plus a 3-day forecast
- **Cycle ring** — cycle day, phase and the perimenstrual migraine window (day −2 to +3)
- **Suspects** — likely personal triggers (exposure on the day of or the day before an attack)
- **Warning signs** — early (prodrome) symptoms that tend to come before attacks
- **Pill days** — acute-medication days against the medication-overuse limits
- **Streaks and badges** — game-style motivation to keep logging

North-star outcome: **fewer monthly migraine days and less disability (MIDAS)**, plus a sense of control between attacks.

## Project layout

```
web/index.html          the app (one self-contained page; served by the backend at /)
render.yaml             one-click Render deployment
backend/                Python service: voice/chat harness, meal photos, weather, ML models, API
  └─ README.md          architecture, model results, API, what's needed before real users
docs/research-notes.md  science, patient experience, trigger evidence, sources
docs/ml-plan.md         modelling roadmap (forecasting, triggers, wearables)
```

## Deploy the MVP (Render, about 5 minutes)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/ashandilgith/neural_tea)

1. Click the button and sign in to Render. It reads `render.yaml` and sets up one web service.
2. When asked, paste:
   - `OPENAI_API_KEY`: your OpenAI key. It stays on the server and never reaches the app or the repo.
   - `HALO_ADMIN_TOKEN`: a password you choose for the admin dashboard.
3. Click **Apply**. The first build takes about 5 minutes: it installs packages and trains a starter model on simulated data.
4. Open `https://<your-service>.onrender.com`:
   - `/`: the app. Share this link with testers. Each phone or browser becomes its own user and starts with a short setup chat.
   - `/admin`: token use, estimated cost and activity per user, plus testers' feedback. It needs the admin password.
   - `/health`: shows which model provider is active.

The blueprint uses Render's Starter plan with a 1 GB disk, so diaries survive restarts. For a throwaway demo, set
`plan: free` and remove the `disk` block in `render.yaml`. Data then resets whenever the service restarts or
sleeps.

**What testers get:** talk or type to Halo (speech uses the phone's own voice features: Chrome and Android work
best; on iPhone use Safari), take meal photos, tap factors on the Today screen, see tomorrow's forecast from the
model, and send feedback from Settings. Each user is capped at `HALO_USER_DAILY_TOKENS` per day (default 150k) to
protect your bill.

**Run locally:** `cd backend && pip install -r requirements.txt && python -m scripts.train_population --synthetic 150 && OPENAI_API_KEY=sk-... HALO_ADMIN_TOKEN=pick-one uvicorn halo.api:app`, then open http://localhost:8000.
Tests: `python -m pytest -q tests`. More detail: [backend/README.md](backend/README.md).

## Two ways the front end runs

`web/index.html` detects where it is running:
- **Served by the backend** (Render or local): chat, storage and forecasts go to the API, and speech uses the browser's Web Speech API.
- **As a Claude artifact:** it uses the platform's capabilities instead:

| Capability | Used for | Without it |
|---|---|---|
| `dictation` | speech to text (Chromium browsers / Claude desktop app) | typing box |
| `sample` | Claude turns speech into diary JSON and writes the reply | regex fallback parser |
| `tts` | spoken replies | text only |
| `db` + `user` | private per-user storage | `localStorage` |

## Data model (one document per user per day)

```json
{
  "date": "2026-12-09",
  "sleepHrs": 5.5, "sleepQ": 2,
  "stress": 1,
  "skippedMeal": false, "caffeine": 2, "alcohol": 0,
  "screenHeavy": true, "exercise": false, "period": false,
  "prodrome": ["yawning", "cravings"],
  "attack": {
    "severity": 2, "start": "14:30", "aura": false, "relief": 2,
    "meds": [{ "name": "Sumatriptan", "type": "triptan" }]
  },
  "note": "long flight",
  "updatedAt": 1765240000000
}
```

Profile: `{ track, cycleLen, periodLen, lastPeriod }`.
Medication types: `triptan | gepant | nsaid | paracetamol | combo | opioid | ergot | other`.

## Current logic (rules-based, v1)

- **Risk score** = baseline + recent attack load (last 30 days) + perimenstrual window + short sleep + stress let-down (high stress yesterday, low today) + missed meal + alcohol + early signs. Capped at 95.
- **Suspects** compare P(attack on day or next | exposed) with P(attack | not exposed), shown only after 14 logged days and 3 attacks.
- **Pill days** follow ICHD-3 thresholds: triptans, combination painkillers and opioids on 10 or more days a month; simple painkillers on 15 or more. Gepants are excluded.

## Safety

The voice prompt tells Halo never to diagnose or give dosing advice, and to send the person to urgent care for red flags (sudden worst headache, one-sided weakness, trouble speaking, fever with a stiff neck, headache after head injury, aura lasting over an hour). Risk forecasts can become regulated as a medical device: keep them framed as information, not treatment advice.
