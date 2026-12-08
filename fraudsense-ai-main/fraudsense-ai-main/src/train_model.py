"""
FraudSense AI — XGBoost Fraud Detection Model Training
Dataset: Kaggle Credit Card Fraud Detection
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score
)
import shap
import joblib
import json
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_and_prepare_data(path: str = DATA_PATH):
    df = pd.read_csv(path)
    print(f"Dataset shape: {df.shape}")
    print(f"Fraud rate: {df['Class'].mean():.4%}")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    scaler = StandardScaler()
    X[["Amount", "Time"]] = scaler.fit_transform(X[["Amount", "Time"]])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    return X_train, X_test, y_train, y_test, X.columns.tolist()


def train_xgboost(X_train, y_train):
    fraud_ratio = (y_train == 0).sum() / (y_train == 1).sum()

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=fraud_ratio,
        eval_metric="aucpr",
        use_label_encoder=False,
        random_state=42,
    )

    model.fit(X_train, y_train, verbose=False)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    auc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print(f"ROC-AUC: {auc:.4f}")
    print(f"Average Precision: {ap:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    metrics = {
        "roc_auc": round(auc, 4),
        "average_precision": round(ap, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
    return metrics, y_prob


def cross_validate(model, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"\n5-Fold CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    return {"cv_mean": round(scores.mean(), 4), "cv_std": round(scores.std(), 4)}


def compute_shap_values(model, X_test, feature_names):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[:500])

    importance = np.abs(shap_values).mean(axis=0)
    shap_importance = dict(zip(feature_names, [round(float(v), 6) for v in importance]))
    shap_importance = dict(sorted(shap_importance.items(), key=lambda x: x[1], reverse=True))

    print("\n--- Top 10 SHAP Features ---")
    for feat, val in list(shap_importance.items())[:10]:
        print(f"  {feat}: {val:.6f}")

    return shap_importance


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading data...")
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data()

    print("Training XGBoost...")
    model = train_xgboost(X_train, y_train)

    print("Evaluating...")
    metrics, y_prob = evaluate_model(model, X_test, y_test)
    cv_metrics = cross_validate(model, X_train, y_train)
    metrics["cross_validation"] = cv_metrics

    print("Computing SHAP values...")
    shap_importance = compute_shap_values(model, X_test, feature_names)
    metrics["shap_importance"] = shap_importance

    joblib.dump(model, os.path.join(MODEL_DIR, "xgboost_fraud.pkl"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved to {MODEL_DIR}/xgboost_fraud.pkl")
    print(f"Metrics saved to {MODEL_DIR}/metrics.json")


if __name__ == "__main__":
    main()
