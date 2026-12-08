"""
FraudSense AI -- Streamlit Demo
Real-time fraud detection with XGBoost + SHAP explainability.
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os
import shap

st.set_page_config(page_title="FraudSense AI", page_icon="", layout="wide")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(MODEL_DIR, "xgboost_fraud.pkl"))
    explainer = shap.TreeExplainer(model)
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    return model, explainer, metrics


model, explainer, metrics = load_model()

FEATURE_NAMES = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]

# --- Sidebar ---
st.sidebar.title("FraudSense AI")
st.sidebar.markdown("Real-time fraud detection with **XGBoost** + **SHAP** explainability")
st.sidebar.markdown("---")
st.sidebar.markdown("**Model Performance**")
st.sidebar.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
st.sidebar.metric("Average Precision", f"{metrics['average_precision']:.4f}")
cv = metrics.get("cross_validation", {})
st.sidebar.metric("5-Fold CV AUC", f"{cv.get('cv_mean', 'N/A')}")
st.sidebar.markdown("---")
st.sidebar.markdown("**Top SHAP Features**")
shap_imp = metrics.get("shap_importance", {})
for feat, val in list(shap_imp.items())[:5]:
    st.sidebar.text(f"{feat}: {val:.4f}")

# --- Main ---
st.title("FraudSense AI")
st.markdown("Enter transaction features below or use a random sample to get a **real-time fraud prediction** with SHAP explanation.")

tab1, tab2, tab3 = st.tabs(["Predict", "Batch Analysis", "Model Info"])

with tab1:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Transaction Input")

        mode = st.radio("Input mode", ["Random Sample", "Manual Input"], horizontal=True)

        if mode == "Random Sample":
            sample_type = st.selectbox("Sample type", ["Random Normal", "Likely Fraud", "Edge Case"])

            if st.button("Generate & Predict", type="primary"):
                np.random.seed(None)
                if sample_type == "Likely Fraud":
                    features = np.random.randn(30)
                    features[13] = np.random.uniform(-5, -3)  # V14 strong negative
                    features[3] = np.random.uniform(3, 6)     # V4 high
                    features[11] = np.random.uniform(-4, -2)  # V12 negative
                    features[28] = np.random.uniform(500, 5000)  # Amount high
                elif sample_type == "Edge Case":
                    features = np.random.randn(30)
                    features[13] = np.random.uniform(-2, -1)  # V14 mild
                    features[28] = np.random.uniform(200, 800)
                else:
                    features = np.random.randn(30)
                    features[28] = np.random.uniform(5, 200)  # Normal amount
                    features[29] = np.random.uniform(0, 170000)  # Time

                st.session_state["features"] = features
                st.session_state["predicted"] = True

        else:
            st.markdown("Enter 30 feature values (V1-V28, Amount, Time):")
            manual_input = st.text_area(
                "Features (comma-separated)",
                value=",".join(["0.0"] * 30),
                height=100,
            )
            if st.button("Predict", type="primary"):
                try:
                    features = np.array([float(x.strip()) for x in manual_input.split(",")])
                    if len(features) != 30:
                        st.error(f"Expected 30 features, got {len(features)}")
                    else:
                        st.session_state["features"] = features
                        st.session_state["predicted"] = True
                except ValueError:
                    st.error("Invalid input. Enter numeric values separated by commas.")

    with col2:
        if st.session_state.get("predicted"):
            features = st.session_state["features"]

            prob = model.predict_proba(features.reshape(1, -1))[0, 1]
            risk_score = int(prob * 100)
            prediction = "FRAUD" if prob > 0.5 else "LEGIT"

            st.subheader("Prediction Result")

            if prediction == "FRAUD":
                st.error(f"FRAUD DETECTED -- Risk Score: {risk_score}/100")
            elif risk_score > 30:
                st.warning(f"REVIEW -- Risk Score: {risk_score}/100")
            else:
                st.success(f"LEGIT -- Risk Score: {risk_score}/100")

            st.metric("Fraud Probability", f"{prob:.4f}")

            # SHAP explanation
            st.subheader("SHAP Explanation")
            shap_values = explainer.shap_values(features.reshape(1, -1))[0]

            feature_impact = sorted(
                zip(FEATURE_NAMES, shap_values, features),
                key=lambda x: abs(x[1]),
                reverse=True,
            )

            # Top features bar chart
            top_n = 10
            top_features = feature_impact[:top_n]
            df_shap = pd.DataFrame(
                {
                    "Feature": [f[0] for f in top_features],
                    "SHAP Value": [f[1] for f in top_features],
                    "Feature Value": [f[2] for f in top_features],
                }
            )

            st.bar_chart(df_shap.set_index("Feature")["SHAP Value"])

            st.markdown("**Feature Details:**")
            for feat, shap_val, feat_val in top_features[:5]:
                direction = "increases" if shap_val > 0 else "decreases"
                st.text(f"  {feat} = {feat_val:.4f} --> {direction} fraud risk (SHAP: {shap_val:+.4f})")

            # Risk assessment
            st.subheader("AI Risk Assessment")
            top3 = feature_impact[:3]
            drivers = ", ".join(f"{f[0]} (impact: {f[1]:+.4f})" for f in top3)

            if risk_score > 70:
                action = "BLOCK"
                level = "HIGH RISK"
            elif risk_score > 40:
                action = "REVIEW"
                level = "MEDIUM RISK"
            else:
                action = "ALLOW"
                level = "LOW RISK"

            st.info(
                f"**{level}** -- Score: {risk_score}/100\n\n"
                f"Primary risk drivers: {drivers}\n\n"
                f"Recommended action: **{action}**"
            )

with tab2:
    st.subheader("Batch Transaction Analysis")
    st.markdown("Analyze multiple transactions at once. Generate a batch of random transactions to see model behavior across different risk levels.")

    n_transactions = st.slider("Number of transactions", 10, 200, 50)

    if st.button("Run Batch Analysis", type="primary"):
        np.random.seed(42)
        batch = np.random.randn(n_transactions, 30)
        # Inject some fraud patterns
        n_fraud = max(1, n_transactions // 10)
        for i in range(n_fraud):
            batch[i, 13] = np.random.uniform(-5, -3)
            batch[i, 3] = np.random.uniform(3, 6)
            batch[i, 28] = np.random.uniform(500, 5000)

        probs = model.predict_proba(batch)[:, 1]
        scores = (probs * 100).astype(int)
        preds = ["FRAUD" if p > 0.5 else "LEGIT" for p in probs]

        df_batch = pd.DataFrame({
            "Transaction": [f"TXN-{i+1:04d}" for i in range(n_transactions)],
            "Risk Score": scores,
            "Prediction": preds,
            "Fraud Probability": [f"{p:.4f}" for p in probs],
        })

        col_a, col_b, col_c = st.columns(3)
        fraud_count = sum(1 for p in preds if p == "FRAUD")
        col_a.metric("Total Transactions", n_transactions)
        col_b.metric("Flagged as Fraud", fraud_count)
        col_c.metric("Fraud Rate", f"{fraud_count/n_transactions:.1%}")

        st.dataframe(df_batch, use_container_width=True, hide_index=True)

        st.subheader("Risk Score Distribution")
        hist_data = pd.DataFrame({"Risk Score": scores})
        st.bar_chart(hist_data["Risk Score"].value_counts().sort_index())

with tab3:
    st.subheader("Model Information")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Architecture**")
        st.markdown("""
        - **Algorithm**: XGBoost (Gradient Boosted Trees)
        - **Estimators**: 200
        - **Max Depth**: 6
        - **Learning Rate**: 0.05
        - **Class Imbalance**: `scale_pos_weight` (auto-calculated)
        - **Eval Metric**: AUC-PR
        """)

        st.markdown("**Dataset**")
        st.markdown("""
        - Kaggle Credit Card Fraud Detection
        - 284,807 transactions (Sept 2013, European cardholders)
        - 492 frauds (0.172%)
        - PCA-transformed features (V1-V28) + Amount + Time
        """)

    with col2:
        st.markdown("**Performance Metrics**")
        perf_data = {
            "Metric": ["ROC-AUC", "Average Precision", "Precision (Fraud)", "Recall (Fraud)", "5-Fold CV AUC"],
            "Value": [
                metrics["roc_auc"],
                metrics["average_precision"],
                metrics.get("classification_report", {}).get("Fraud", {}).get("precision", "N/A"),
                metrics.get("classification_report", {}).get("Fraud", {}).get("recall", "N/A"),
                f"{cv.get('cv_mean', 'N/A')} +/- {cv.get('cv_std', 'N/A')}",
            ],
        }
        st.table(pd.DataFrame(perf_data))

        st.markdown("**SHAP Feature Importance (Top 10)**")
        if shap_imp:
            top10 = list(shap_imp.items())[:10]
            df_fi = pd.DataFrame(top10, columns=["Feature", "Importance"])
            st.bar_chart(df_fi.set_index("Feature"))

        st.markdown("**Confusion Matrix**")
        cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
        cm_df = pd.DataFrame(cm, columns=["Predicted Legit", "Predicted Fraud"], index=["Actual Legit", "Actual Fraud"])
        st.table(cm_df)
