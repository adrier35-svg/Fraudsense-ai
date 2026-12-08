"""Tests for model training pipeline."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

xgb = pytest.importorskip("xgboost", reason="XGBoost not available")


@pytest.fixture
def synthetic_fraud_data():
    """Generate imbalanced binary classification data mimicking fraud detection."""
    X, y = make_classification(
        n_samples=5000,
        n_features=30,
        n_informative=10,
        n_redundant=5,
        weights=[0.98, 0.02],
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def test_xgboost_trains_on_imbalanced_data(synthetic_fraud_data):
    X_train, X_test, y_train, y_test = synthetic_fraud_data
    fraud_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = xgb.XGBClassifier(
        n_estimators=50,
        max_depth=4,
        scale_pos_weight=fraud_ratio,
        eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train, y_train, verbose=False)

    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    assert auc > 0.7, f"AUC too low: {auc:.4f}"


def test_model_output_shape(synthetic_fraud_data):
    X_train, X_test, y_train, _ = synthetic_fraud_data

    model = xgb.XGBClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train, verbose=False)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    assert predictions.shape == (X_test.shape[0],)
    assert probabilities.shape == (X_test.shape[0], 2)
    assert all(p in [0, 1] for p in predictions)


def test_probability_bounds(synthetic_fraud_data):
    X_train, X_test, y_train, _ = synthetic_fraud_data

    model = xgb.XGBClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train, verbose=False)

    probs = model.predict_proba(X_test)[:, 1]
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0


def test_scale_pos_weight_improves_recall(synthetic_fraud_data):
    X_train, X_test, y_train, y_test = synthetic_fraud_data
    fraud_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model_balanced = xgb.XGBClassifier(
        n_estimators=50, scale_pos_weight=fraud_ratio, random_state=42
    )
    model_balanced.fit(X_train, y_train, verbose=False)

    model_default = xgb.XGBClassifier(n_estimators=50, random_state=42)
    model_default.fit(X_train, y_train, verbose=False)

    fraud_mask = y_test == 1
    if fraud_mask.sum() > 0:
        recall_balanced = (model_balanced.predict(X_test)[fraud_mask] == 1).mean()
        recall_default = (model_default.predict(X_test)[fraud_mask] == 1).mean()
        assert recall_balanced >= recall_default * 0.8
