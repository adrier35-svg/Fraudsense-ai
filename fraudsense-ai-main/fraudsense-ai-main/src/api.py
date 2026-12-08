"""
FraudSense AI — FastAPI Backend
Real-time fraud detection API with SHAP explanations + LLM insights.
"""

import os
import json
import random
from datetime import datetime, timedelta

import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DASHBOARD_DIR = os.path.join(os.path.dirname(__file__), "..", "dashboard")

app = FastAPI(title="FraudSense AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TransactionRequest(BaseModel):
    features: list[float]


def load_model():
    model_path = os.path.join(MODEL_DIR, "xgboost_fraud.pkl")
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None


def load_metrics():
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            return json.load(f)
    return None


model = load_model()
metrics = load_metrics()


@app.get("/")
def serve_dashboard():
    return FileResponse(os.path.join(DASHBOARD_DIR, "index.html"))


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/api/predict")
def predict(req: TransactionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train_model.py first.")

    features = np.array(req.features).reshape(1, -1)
    prob = model.predict_proba(features)[0, 1]
    risk_score = int(prob * 100)

    return {
        "risk_score": risk_score,
        "fraud_probability": round(float(prob), 4),
        "prediction": "FRAUD" if prob > 0.5 else "LEGIT",
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/api/metrics")
def get_metrics():
    if metrics is None:
        raise HTTPException(status_code=404, detail="No metrics found. Run train_model.py first.")
    return metrics


@app.get("/api/stream")
def get_live_transactions():
    """Simulated live transaction stream for dashboard demo."""
    cities = [
        ("London", "GB", 51.5074, -0.1278),
        ("Amsterdam", "NL", 52.3676, 4.9041),
        ("Berlin", "DE", 52.5200, 13.4050),
        ("New York", "US", 40.7128, -74.0060),
        ("Singapore", "SG", 1.3521, 103.8198),
        ("Dubai", "AE", 25.2048, 55.2708),
        ("São Paulo", "BR", -23.5505, -46.6333),
        ("Tokyo", "JP", 35.6762, 139.6503),
        ("Lagos", "NG", 6.5244, 3.3792),
        ("Mumbai", "IN", 19.0760, 72.8777),
    ]

    transactions = []
    for i in range(20):
        city, country, lat, lng = random.choice(cities)
        is_fraud = random.random() < 0.08
        amount = round(random.uniform(5000, 50000) if is_fraud else random.uniform(10, 2000), 2)
        risk = random.randint(70, 99) if is_fraud else random.randint(2, 45)

        transactions.append({
            "id": f"TXN-{random.randint(100000, 999999)}",
            "amount": amount,
            "currency": random.choice(["USD", "EUR", "GBP"]),
            "merchant": random.choice([
                "Amazon", "Stripe", "PayPal", "Shopify", "Unknown Merchant",
                "Wire Transfer", "Crypto Exchange", "ATM Withdrawal",
            ]),
            "city": city,
            "country": country,
            "lat": lat,
            "lng": lng,
            "risk_score": risk,
            "prediction": "FRAUD" if is_fraud else "LEGIT",
            "timestamp": (datetime.utcnow() - timedelta(seconds=random.randint(0, 300))).isoformat(),
        })

    return sorted(transactions, key=lambda x: x["timestamp"], reverse=True)


@app.get("/api/fraud-rate")
def get_fraud_rate():
    """Simulated 24h fraud rate data for chart."""
    hours = []
    for i in range(24):
        hour = (datetime.utcnow() - timedelta(hours=23 - i)).strftime("%H:00")
        rate = round(random.uniform(0.01, 0.06), 4)
        volume = random.randint(800, 3000)
        flagged = int(volume * rate)
        hours.append({
            "hour": hour,
            "fraud_rate": rate,
            "total_transactions": volume,
            "flagged": flagged,
        })
    return hours


@app.get("/api/shap-features")
def get_shap_features():
    """Return SHAP feature importance from trained model."""
    if metrics and "shap_importance" in metrics:
        top_10 = dict(list(metrics["shap_importance"].items())[:10])
        return {"source": "model", "features": top_10}

    return {
        "source": "demo",
        "features": {
            "V14": 0.1823, "V17": 0.1245, "V12": 0.1102, "V10": 0.0987,
            "V16": 0.0876, "V3": 0.0754, "V7": 0.0698, "V11": 0.0543,
            "Amount": 0.0432, "V4": 0.0387,
        },
    }


@app.get("/api/alerts")
def get_alerts():
    """System alerts for dashboard."""
    alert_templates = [
        {"level": "critical", "message": "Unusual spike in high-value transactions from NG region"},
        {"level": "warning", "message": "Model confidence below threshold for 12 transactions"},
        {"level": "info", "message": "Daily model retraining completed — AUC: 0.9847"},
        {"level": "critical", "message": "Velocity check: 5 transactions in 2 min from same card"},
        {"level": "warning", "message": "New merchant pattern detected — requires review"},
        {"level": "info", "message": "SHAP explainer cache refreshed — 500 samples processed"},
    ]
    for alert in alert_templates:
        alert["timestamp"] = (
            datetime.utcnow() - timedelta(minutes=random.randint(1, 120))
        ).isoformat()
    return sorted(alert_templates, key=lambda x: x["timestamp"], reverse=True)


if os.path.exists(DASHBOARD_DIR):
    app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="static")
