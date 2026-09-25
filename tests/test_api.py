import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("STORAGE_URI", f"file://{tmp_path}")
    from src.api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200


def test_predict_returns_response(client):
    r = client.post("/predict", json={
        "generation": 11, "storage_gb": 128, "grade": "Grade B",
        "customer_type": "B2B", "month": "2026-10-01",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["price"] > 0
    assert body["lo"] <= body["price"] <= body["hi"]