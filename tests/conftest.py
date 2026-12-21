"""
Model bir marta o'qitiladi (session fixture) va har bir test o'z vaqtinchalik MODEL_DIR'ida ishlaydi —
testlar haqiqiy models/ papkasiga tegmaydi.
"""
import pytest
from fastapi.testclient import TestClient

from app import model

API_KEY = "test-secret-key"

HOT = dict(source="referral", industry="it", company_size="51-200", pages_visited=12, time_on_site_min=25,
           viewed_pricing=True, email_opens=6, response_time_hours=0.5, budget_mln=50)
COLD = dict(source="cold_call", industry="retail", company_size="1-10", pages_visited=0, time_on_site_min=0.5,
            viewed_pricing=False, email_opens=0, response_time_hours=48, budget_mln=2)
WARM = dict(source="website", industry="retail", company_size="11-50", pages_visited=5, time_on_site_min=6,
            viewed_pricing=False, email_opens=2, response_time_hours=3, budget_mln=15)


@pytest.fixture(scope="session")
def bundle():
    return model.train()


@pytest.fixture
def client(tmp_path, monkeypatch, bundle):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("API_KEY", API_KEY)
    model.save(bundle, tmp_path)            # tayyor model — server ishga tushishi tez
    from app.main import app

    with TestClient(app) as c:
        yield c
