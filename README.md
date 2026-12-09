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
web/index.html          front-end prototype (one self-contained page)
backend/                Python service: voice/chat harness, meal photos, weather, ML models, API
  └─ README.md          architecture, model results, API, what's needed before real users
docs/research-notes.md  science, patient experience, trigger evidence, sources
docs/ml-plan.md         modelling roadmap (forecasting, triggers, wearables)
```

**Backend quick start:** `cd backend && pip install -r requirements.txt && python -m pytest -q tests`.
See [backend/README.md](backend/README.md).

The front end doesn't call the backend yet. Connecting it means pointing the Talk tab at `POST /chat`,
and the Today and Patterns tabs at `/forecast` and `/triggers`.

## Running the prototype

The published version runs as a Claude artifact, which provides these platform capabilities:

| Capability | Used for | Without it |
|---|---|---|
| `dictation` | speech to text (Chromium browsers / Claude desktop app) | typing box |
| `sample` | Claude turns speech into diary JSON and writes the reply | regex fallback parser |
| `tts` | spoken replies | text only |
| `db` + `user` | private per-user storage | `localStorage` |

Opened as a plain file (`web/index.html`), the page still works, falling back to typing, the rule-based parser and on-device storage.

**To deploy outside Claude**, replace those four with your own stack, for example:
- Speech: Web Speech API, Whisper or Deepgram
- Language model: any LLM API behind your own backend (never expose keys in the page)
- Voice output: `speechSynthesis` or a TTS API
- Storage: Supabase, Firebase or Postgres, with per-user row security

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
