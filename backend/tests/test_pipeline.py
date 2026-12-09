from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from halo.db import DB
from halo.features import PERSONAL_FEATURES, build_frame
from halo.llm.fake import FakeLLM, text, tool
from halo.llm.harness import URGENT_REPLY, Harness
from halo.model.forecaster import Forecaster, build_population_table
from halo.model.personal import PersonalModel
from halo.model.population import PopulationModel, expand_soft_labels
from halo.model.priors import onboarding_prior
from halo.model.triggers import find_triggers
from halo.synth import make_cohort
from halo.vision import analyze_meal

TODAY = date(2026, 12, 9)
NOW = datetime(2026, 12, 9, 9, 30)


@pytest.fixture(scope="module")
def cohort():
    db = DB(":memory:")
    uids = make_cohort(db, n_users=40, n_days=150, seed=3, end=TODAY)
    pop = PopulationModel().fit(build_population_table(db, uids[:30], end=TODAY))
    return db, uids, pop


# ---------- labels and features ----------
def test_unlogged_days_are_unknown_not_migraine_free():
    db = DB(":memory:")
    u = db.create_user()
    db.update_profile(u, {"has_cycle": False}, done=True)
    db.upsert_day(u, "2026-12-01", {"sleep_hrs": 7}, no_attack=1)
    db.upsert_day(u, "2026-12-02", {"sleep_hrs": 5}, no_attack=1)
    # 12-03 not logged at all, 12-04 attack told the next day
    db.add_attack(u, "2026-12-04", severity=2, source="backfill")
    f = build_frame(db, u, end=date(2026, 12, 4))
    y = f["y"].to_dict()
    assert y[pd.Timestamp("2026-12-01")] == 0          # 12-02 confirmed free
    assert np.isnan(y[pd.Timestamp("2026-12-02")])     # 12-03 unknown
    assert y[pd.Timestamp("2026-12-03")] == 1          # 12-04 attack


def test_soft_labels_split_unknown_rows():
    df = pd.DataFrame({"y": [0, 1, np.nan], "logged": [1, 1, 0]})
    rows, y, w = expand_soft_labels(df, "soft", q=0.4)
    assert len(rows) == 4 and list(y) == [0, 1, 1, 0] and np.allclose(w, [1, 1, 0.4, 0.6])
    rows, y, w = expand_soft_labels(df, "exclude")
    assert len(rows) == 2


def test_feature_frame_has_all_columns(cohort):
    db, uids, _ = cohort
    f = build_frame(db, uids[0], end=TODAY)
    for c in PERSONAL_FEATURES + ["p_change", "ac_cold", "attacks_30d", "y"]:
        assert c in f.columns
    assert f["pressure_drop"].notna().mean() > 0.9


# ---------- priors and personal model ----------
def test_onboarding_prior_maps_words_and_shrinks():
    pri = onboarding_prior({"has_cycle": True, "migraine_days_per_month": 6,
                            "self_reported_triggers": [{"trigger": "red wine", "confidence": 1.0},
                                                       {"trigger": "my period", "confidence": 0.5}]})
    assert 0 < pri["mu"]["peri_tomorrow"] < pri["mu"]["alcohol2"] <= 0.6
    assert pri["mu"]["chocolate"] == 0
    assert 0.1 < pri["base_rate"] < 0.2


def test_onboarding_weight_fades_with_use():
    X = np.zeros((0, len(PERSONAL_FEATURES)))
    m = PersonalModel(mu={"alcohol2": 0.6}, base_logit=-2.0, half_days=30)
    assert m.prior_weight(0) == 1 and m.prior_weight(30) == 0.5 and m.prior_weight(300) < 0.1
    m.fit(X, np.zeros(0), None)
    assert m.weights()["alcohol2"] == pytest.approx(0.6)


def test_personal_model_learns_real_trigger_against_prior():
    rng = np.random.default_rng(0)
    n = 1000
    X = (rng.random((n, len(PERSONAL_FEATURES))) < 0.2).astype(float)
    j = PERSONAL_FEATURES.index("long_fast")
    logit = -2.3 + 1.5 * X[:, j]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    early = PersonalModel(mu={"chocolate": 0.6}, base_logit=-2.3, half_days=30).fit(X[:40], y[:40], None)
    late = PersonalModel(mu={"chocolate": 0.6}, base_logit=-2.3, half_days=30).fit(X, y, None)
    assert late.weights()["long_fast"] > 1.0          # learned a trigger nobody reported
    assert abs(late.weights()["chocolate"]) < 0.3     # a wrong onboarding belief fades with data
    assert early.weights()["chocolate"] > late.weights()["chocolate"]


# ---------- population + forecaster ----------
def test_forecast_end_to_end(cohort):
    db, uids, pop = cohort
    fc = Forecaster(db, population=pop)
    out = fc.forecast(uids[-1], for_date=TODAY)
    assert 0 < out["p"] < 1 and out["level"] in ("clear", "cloudy", "stormy")
    assert 0 < out["onboarding_weight"] < 1
    assert all("label" in r for r in out["reasons"])


def test_population_model_beats_chance(cohort):
    from sklearn.metrics import roc_auc_score
    db, uids, pop = cohort
    test = build_population_table(db, uids[30:], end=TODAY)
    test = test[~test["y"].isna()]
    assert roc_auc_score(test["y"], pop.predict_proba(test)) > 0.7


def test_trigger_finder_runs(cohort):
    db, uids, _ = cohort
    out = find_triggers(build_frame(db, uids[0], end=TODAY))
    assert out["status"] == "ok" or out["status"].startswith("need")
    if out["status"] == "ok":
        assert {"factor", "or_", "verdict"} <= set(out["factors"][0])


# ---------- conversation harness ----------
def _fresh_user(db):
    u = db.create_user()
    db.conn.execute("UPDATE users SET created_at='2026-12-01T08:00:00' WHERE id=?", (u,))
    db.conn.commit()
    return u


def test_onboarding_flow_saves_profile_and_finishes():
    db = DB(":memory:")
    u = _fresh_user(db)
    llm = FakeLLM([
        [tool("save_profile", {"city": "Manila", "has_cycle": True, "typical_sleep_hrs": 6.5})],
        [text("Nice. Do you usually spend the day in air-con?")],
        [tool("save_profile", {"works_in_ac": "yes", "typical_caffeine_cups": 2, "migraine_days_per_month": "skip",
                               "self_reported_triggers": [{"trigger": "chocolate", "confidence": 0.8}]}),
         tool("finish_onboarding", {})],
        [text("All set. Just tell me about your day any time.")],
    ])
    h = Harness(db, llm, geocode_fn=lambda c: (14.6, 121.0))
    r1 = h.handle(u, "I'm in Manila, I get periods, I sleep about six and a half hours", now=NOW)
    assert r1["mode"] == "onboarding" and "air-con" in r1["reply"]
    r2 = h.handle(u, "Yes, office AC all day, two coffees, chocolate gets me", now=NOW)
    assert r2["onboarding_done"] and r2["mode"] == "daily"
    prof = db.get_user(u)["profile"]
    assert prof["lat"] == 14.6 and prof["works_in_ac"] is True and prof["migraine_days_per_month"] == "skip"
    assert onboarding_prior(prof)["base_rate"] > 0  # 'skip' falls back to a typical rate


def test_finish_refused_until_required_fields():
    db = DB(":memory:")
    u = _fresh_user(db)
    llm = FakeLLM([[tool("finish_onboarding", {})], [text("One more thing: where do you live?")]])
    r = Harness(db, llm).handle(u, "hi", now=NOW)
    assert r["mode"] == "onboarding"
    tool_result = llm.calls[1]["messages"][-1]["content"][0]["content"]
    assert "still needed" in tool_result


def test_daily_logging_backfill_and_validation():
    db = DB(":memory:")
    u = _fresh_user(db)
    db.update_profile(u, {"has_cycle": False}, done=True)
    llm = FakeLLM([
        [tool("log_day", {"date": "2026-12-09", "sleep_hrs": 5, "stress": 9, "prodrome": ["yawning", "bogus"]}),
         tool("log_attack", {"onset_date": "2026-12-08", "severity": 3, "meds": [{"name": "sumatriptan", "type": "triptan"}]}),
         tool("log_day", {"date": "2027-01-01", "sleep_hrs": 8})],
        [text("Got it: short sleep and a bad one yesterday. Any yawning or cravings today?")],
    ])
    r = Harness(db, llm).handle(u, "slept 5 hours, really stressed, yesterday I had a bad migraine", now=NOW)
    day = db.get_day(u, "2026-12-09")
    assert day["sleep_hrs"] == 5 and day["stress"] == 3 and day["prodrome"] == ["yawning"]
    att = db.attacks(u)
    assert att[0]["onset_date"] == "2026-12-08" and att[0]["source"] == "backfill"
    results = llm.calls[1]["messages"][-1]["content"]
    assert "out of range" in results[2]["content"]  # future date refused
    assert "migraine" in r["saved"]


def test_unknown_days_are_offered_to_model():
    db = DB(":memory:")
    u = _fresh_user(db)
    db.update_profile(u, {}, done=True)
    db.upsert_day(u, "2026-12-08", {}, no_attack=1)
    llm = FakeLLM([[text("Did you have a migraine on Sunday?")]])
    Harness(db, llm).handle(u, "hey", now=NOW)
    sys = llm.calls[0]["system"]
    assert "2026-12-07" in sys and "2026-12-08" not in sys.split("unknown_days")[1][:40]


def test_red_flags_bypass_the_model():
    db = DB(":memory:")
    u = _fresh_user(db)
    llm = FakeLLM()
    r = Harness(db, llm).handle(u, "this is the worst headache of my life and my arm is numb", now=NOW)
    assert r["urgent"] and r["reply"] == URGENT_REPLY and not llm.calls


def test_meal_photo_goes_through_vision_and_into_features():
    db = DB(":memory:")
    u = _fresh_user(db)
    db.update_profile(u, {}, done=True)
    vision_llm = FakeLLM([[text('{"is_food": true, "summary": "pepperoni pizza", '
                                '"flags": {"processed_meat": true, "aged_cheese": true}, "confidence": 0.8}')]])
    h = Harness(db, FakeLLM([[text("Pizza noted. Enjoy!")]]),
                vision_fn=lambda img, mt, taken_at=None: analyze_meal(vision_llm, img, mt, taken_at))
    r = h.handle(u, "", image=b"\xff\xd8fakejpeg", image_type="image/jpeg", now=NOW)
    assert "meal photo" in r["saved"]
    meal = db.meals(u)[0]
    assert meal["source"] == "photo" and meal["analysis"]["flags"]["aged_cheese"]
    db.upsert_day(u, meal["date"], {"sleep_hrs": 7})
    f = build_frame(db, u, end=date.fromisoformat(meal["date"]))
    assert f["aged_food"].iloc[-1] == 1


def test_indoor_sensor_drives_ac_feature():
    from halo.indoor import ingest
    db = DB(":memory:")
    u = db.create_user()
    d = "2026-12-01"
    db.upsert_day(u, d, {"sleep_hrs": 7})
    db.put_weather(u, [(f"{d}T{h:02d}:00:00", 1010, 33.0, 70) for h in range(24)])
    ingest(db, u, [{"ts": f"{d}T{h:02d}:00:00", "temp_c": 20.5} for h in range(9, 19)] +
           [{"ts": "bad", "temp_c": 1}, {"ts": f"{d}T10:00:00", "temp_c": 99}])
    f = build_frame(db, u, end=date(2026, 12, 1))
    assert f["ac_gap"].iloc[0] > 10 and f["ac_cold"].iloc[0] == 1
