import os
from datetime import date, timedelta

os.environ["HALO_LLM"] = "fake"
os.environ["HALO_DB"] = ":memory:"

from fastapi.testclient import TestClient  # noqa: E402

from halo import api  # noqa: E402

client = TestClient(api.app)


def test_serves_app_pointed_at_this_server():
    r = client.get("/")
    assert r.status_code == 200 and "window.HALO_API=''" in r.text and "<!--HALO_API-->" not in r.text


def test_tap_logging_round_trip():
    uid = client.post("/users").json()["user_id"]
    today = date.today().isoformat()
    body = {"day": {"sleep_hrs": 5, "stress": 7, "prodrome": ["yawning", "nope"], "exercise": True},
            "attack": {"severity": 3, "meds": [{"name": "Triptan", "type": "triptan"}]}}
    assert client.put(f"/days/{uid}/{today}", json=body).status_code == 200
    d = client.get(f"/days/{uid}").json()
    day = next(x for x in d["days"] if x["date"] == today)
    assert day["stress"] == 3 and day["prodrome"] == ["yawning"] and day["exercise"] is True
    assert d["attacks"][0]["severity"] == 3 and d["onboarding_done"] is False
    # untoggle: removing the migraine and the early sign
    client.put(f"/days/{uid}/{today}", json={"day": {"sleep_hrs": 5}, "attack": None})
    d = client.get(f"/days/{uid}").json()
    assert d["attacks"] == [] and "prodrome" not in next(x for x in d["days"] if x["date"] == today)


def test_profile_and_forecast_for_new_user():
    uid = client.post("/users").json()["user_id"]
    lp = (date.today() - timedelta(days=26)).isoformat()
    assert client.post(f"/profile/{uid}", json={"has_cycle": True, "cycle_len": 28, "last_period_start": lp}).json()["ok"]
    f = client.get(f"/forecast/{uid}").json()
    assert 0 < f["p"] < 1 and f["level"] in ("clear", "cloudy", "stormy")


def test_rejects_bad_dates_and_unknown_users():
    uid = client.post("/users").json()["user_id"]
    far = (date.today() + timedelta(days=5)).isoformat()
    assert client.put(f"/days/{uid}/{far}", json={"day": {}}).status_code == 400
    assert client.get("/days/nobody").status_code == 404


# ---------- admin dashboard, feedback, token use ----------
def test_admin_needs_token(monkeypatch):
    from halo.config import settings
    monkeypatch.setattr(settings, "admin_token", "")
    assert client.get("/admin/api/usage").status_code == 403
    monkeypatch.setattr(settings, "admin_token", "s3cret")
    assert client.get("/admin/api/usage", headers={"X-Admin-Token": "nope"}).status_code == 401
    assert "Halo admin" in client.get("/admin").text


def test_usage_recorded_per_user_and_feedback_listed(monkeypatch):
    from halo.config import settings
    monkeypatch.setattr(settings, "admin_token", "s3cret")
    uid = client.post("/users").json()["user_id"]
    client.post("/chat", json={"user_id": uid, "text": "slept 6 hours"})
    client.post("/feedback", json={"user_id": uid, "text": "Love the weather orb", "rating": 5})
    rep = client.get("/admin/api/usage", headers={"X-Admin-Token": "s3cret"}).json()
    me = next(u for u in rep["users"] if u["id"] == uid)
    assert me["calls"] >= 2 and me["input_tokens"] > 0 and me["messages"] >= 2
    assert rep["feedback"][0]["text"] == "Love the weather orb"
    assert rep["daily"] and rep["by_model"]


def test_daily_token_cap(monkeypatch):
    from halo.config import settings
    uid = client.post("/users").json()["user_id"]
    monkeypatch.setattr(settings, "user_daily_tokens", 1)
    r = client.post("/chat", json={"user_id": uid, "text": "hello again"}).json()
    assert r["mode"] == "capped"
