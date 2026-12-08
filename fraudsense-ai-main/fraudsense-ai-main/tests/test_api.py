"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "timestamp" in data


def test_stream_endpoint():
    response = client.get("/api/stream")
    assert response.status_code == 200
    transactions = response.json()
    assert isinstance(transactions, list)
    assert len(transactions) == 20
    for txn in transactions:
        assert "id" in txn
        assert "amount" in txn
        assert "risk_score" in txn
        assert "prediction" in txn
        assert txn["prediction"] in ["FRAUD", "LEGIT"]
        assert 0 <= txn["risk_score"] <= 100


def test_fraud_rate_endpoint():
    response = client.get("/api/fraud-rate")
    assert response.status_code == 200
    hours = response.json()
    assert len(hours) == 24
    for h in hours:
        assert "hour" in h
        assert "fraud_rate" in h
        assert 0 <= h["fraud_rate"] <= 1


def test_shap_features_endpoint():
    response = client.get("/api/shap-features")
    assert response.status_code == 200
    data = response.json()
    assert "features" in data
    assert len(data["features"]) > 0


def test_alerts_endpoint():
    response = client.get("/api/alerts")
    assert response.status_code == 200
    alerts = response.json()
    assert isinstance(alerts, list)
    for alert in alerts:
        assert alert["level"] in ["critical", "warning", "info"]
        assert "message" in alert


def test_predict_without_model():
    response = client.post("/api/predict", json={"features": [0.0] * 30})
    # Either 200 (model loaded) or 503 (model not loaded) is acceptable
    assert response.status_code in [200, 503]
