import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))




from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health_route():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "preprocessor_loaded" in data


def test_predict_ok():
    payload = {
        "data": [
            {
                "age": 30,
                "revenu_estime_mois": 2500,
                "region": "Nord"
            }
        ]
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1


def test_predict_missing_data():
    payload = {"data": []}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400  # No data provided


def test_retrain_minimal():
    # petit dataset artificiel pour tester que la route répond
    payload = {
        "epochs": 2,
        "data": [
            {
                "age": 30,
                "revenu_estime_mois": 2500,
                "region": "Nord",
                "montant_pret": 15000
            },
            {
                "age": 45,
                "revenu_estime_mois": 3200,
                "region": "Sud",
                "montant_pret": 22000
            }
        ]
    }

    resp = client.post("/retrain", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "message" in data
    assert "metrics" in data
