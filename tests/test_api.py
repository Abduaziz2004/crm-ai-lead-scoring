"""API testlari: baholash, batch, CSV, xavfsizlik, qayta o'qitish."""
import io
from dataclasses import replace

import pandas as pd

from app.data import generate
from tests.conftest import API_KEY, COLD, HOT

AUTH = {"X-API-Key": API_KEY}


def test_health_and_ui(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "AI Lead Scoring" in client.get("/").text
    assert client.get("/openapi.json").status_code == 200


def test_score_with_explanation(client):
    r = client.post("/score", json={**HOT, "id": "crm-42"}).json()
    assert r["id"] == "crm-42" and r["tier"] == "hot" and r["recommendation"].startswith("🔥")
    assert r["factors"] and {"feature", "label", "value", "impact"} <= r["factors"][0].keys()
    assert client.post("/score?explain=false", json=HOT).json()["factors"] is None


def test_validation(client):
    assert client.post("/score", json={**HOT, "source": "tiktok_x"}).status_code == 422
    assert client.post("/score", json={**HOT, "pages_visited": -1}).status_code == 422
    assert client.post("/score/batch", json=[]).status_code == 422


def test_batch_sorted_with_summary(client):
    r = client.post("/score/batch", json=[{**COLD, "id": "a"}, {**HOT, "id": "b"}]).json()
    assert r["count"] == 2 and [x["id"] for x in r["results"]] == ["b", "a"]
    assert sum(r["tiers"].values()) == 2


def test_batch_limit(client):
    client.app.state.settings = replace(client.app.state.settings, max_batch=1)
    assert client.post("/score/batch", json=[HOT, COLD]).status_code == 413


def test_score_csv(client):
    csv = generate(20).drop(columns=["converted"]).to_csv(index=False).encode()
    res = client.post("/score/csv", files={"file": ("leads.csv", csv, "text/csv")})
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/csv")
    out = pd.read_csv(io.StringIO(res.content.decode("utf-8-sig")))
    assert len(out) == 20 and {"score", "tier", "recommendation"} <= set(out.columns)
    assert out["score"].is_monotonic_decreasing

    bad = client.post("/score/csv", files={"file": ("x.csv", b"name,phone\nAli,1\n", "text/csv")})
    assert bad.status_code == 422 and "yetishmayapti" in bad.json()["detail"]


def test_model_info_and_insights(client):
    info = client.get("/model").json()
    assert info["metrics"]["roc_auc"] > 0.6 and len(info["metrics"]["lift_table"]) == 5
    top = client.get("/model/insights").json()["top_features"]
    assert len(top) == 9 and top[0]["importance"] >= top[-1]["importance"]


def test_train_requires_api_key(client):
    assert client.post("/model/train").status_code == 401
    assert client.post("/model/train", headers={"X-API-Key": "wrong"}).status_code == 401


def test_train_disabled_without_key(client):
    client.app.state.settings = replace(client.app.state.settings, api_key="")
    assert client.post("/model/train", headers=AUTH).status_code == 503


def test_train_from_csv_replaces_model(client):
    csv = generate(1200, seed=9).to_csv(index=False).encode()
    r = client.post("/model/train", headers=AUTH, files={"file": ("history.csv", csv)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_rows"] == 1200 and body["roc_auc"] > 0.6
    info = client.get("/model").json()
    assert info["data_source"] == "upload:history.csv" and info["version"] == body["version"]


def test_train_rejects_bad_csv(client):
    r = client.post("/model/train", headers=AUTH, files={"file": ("h.csv", b"a,b\n1,2\n")})
    assert r.status_code == 422


def test_low_quality_model_is_not_deployed(client):
    df = generate(1000, seed=5)
    df["converted"] = df["converted"].sample(frac=1, random_state=1).to_numpy()   # natijalar tasodifiy
    before = client.get("/model").json()["version"]
    r = client.post("/model/train", headers=AUTH, files={"file": ("noise.csv", df.to_csv(index=False).encode())})
    assert r.status_code == 422 and "sifati past" in r.json()["detail"]
    assert client.get("/model").json()["version"] == before
