"""pytest testlari: pytest -q"""
from fastapi.testclient import TestClient

from app.main import app

HOT = dict(source="referral", industry="it", company_size="51-200", pages_visited=12,
           time_on_site_min=25, viewed_pricing=True, email_opens=6, response_time_hours=0.5, budget_mln=50)
COLD = dict(source="cold_call", industry="retail", company_size="1-10", pages_visited=0,
            time_on_site_min=0.5, viewed_pricing=False, email_opens=0, response_time_hours=48, budget_mln=2)


def test_hot_lead_scores_higher_than_cold():
    with TestClient(app) as client:
        hot = client.post("/score", json=HOT).json()
        cold = client.post("/score", json=COLD).json()
        assert hot["score"] > cold["score"]
        assert cold["tier"] == "cold"


def test_validation_rejects_unknown_source():
    with TestClient(app) as client:
        res = client.post("/score", json={**HOT, "source": "tiktok_x"})
        assert res.status_code == 422


def test_batch_and_insights():
    with TestClient(app) as client:
        assert len(client.post("/score/batch", json=[HOT, COLD]).json()) == 2
        assert client.get("/model/insights").json()["top_features"]
