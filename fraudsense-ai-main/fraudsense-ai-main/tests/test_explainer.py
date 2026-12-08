"""Tests for fraud explanation logic."""

import pytest


def test_rule_based_explanation_high_risk():
    from src.fraud_explainer import FraudExplainer

    prediction = {
        "risk_score": 85,
        "top_features": [
            {"feature": "V14", "shap_value": 0.32, "value": -2.1},
            {"feature": "V17", "shap_value": 0.21, "value": -1.8},
            {"feature": "V12", "shap_value": 0.15, "value": -3.2},
        ],
    }

    explanation = FraudExplainer._rule_based_explanation(None, prediction)
    assert "HIGH RISK" in explanation
    assert "BLOCK" in explanation
    assert "V14" in explanation


def test_rule_based_explanation_low_risk():
    from src.fraud_explainer import FraudExplainer

    prediction = {
        "risk_score": 15,
        "top_features": [
            {"feature": "Amount", "shap_value": 0.02, "value": 25.0},
            {"feature": "V3", "shap_value": 0.01, "value": 0.5},
            {"feature": "V7", "shap_value": 0.01, "value": 0.3},
        ],
    }

    explanation = FraudExplainer._rule_based_explanation(None, prediction)
    assert "LOW RISK" in explanation
    assert "ALLOW" in explanation


def test_rule_based_explanation_medium_risk():
    from src.fraud_explainer import FraudExplainer

    prediction = {
        "risk_score": 60,
        "top_features": [
            {"feature": "V10", "shap_value": 0.12, "value": -1.5},
            {"feature": "V16", "shap_value": 0.09, "value": -0.8},
            {"feature": "V4", "shap_value": 0.07, "value": 1.2},
        ],
    }

    explanation = FraudExplainer._rule_based_explanation(None, prediction)
    assert "MEDIUM RISK" in explanation
    assert "REVIEW" in explanation
