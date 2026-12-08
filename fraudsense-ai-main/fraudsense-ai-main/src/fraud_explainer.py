"""
FraudSense AI — LLM-Powered Fraud Explanation Engine
Uses LangChain + OpenAI to generate human-readable explanations for fraud predictions.
"""

import json
import os
from typing import Optional

import joblib
import numpy as np
import shap

try:
    from langchain.prompts import PromptTemplate
    from langchain.chains import LLMChain
    from langchain_openai import ChatOpenAI

    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False


MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

FRAUD_EXPLANATION_PROMPT = PromptTemplate(
    input_variables=["transaction", "risk_score", "top_features", "shap_values"],
    template="""You are a financial crime analyst AI. Analyze this transaction and explain
why it was flagged as potentially fraudulent.

Transaction Details:
{transaction}

Risk Score: {risk_score}/100

Top Contributing Features (SHAP values):
{shap_values}

Provide:
1. A brief risk assessment (2-3 sentences)
2. Key suspicious indicators
3. Recommended action (BLOCK / REVIEW / ALLOW)

Be specific and reference the actual feature values. Write for a compliance officer.""",
)


class FraudExplainer:
    def __init__(self, openai_api_key: Optional[str] = None):
        self.model = joblib.load(os.path.join(MODEL_DIR, "xgboost_fraud.pkl"))
        self.explainer = shap.TreeExplainer(self.model)

        if LANGCHAIN_AVAILABLE and openai_api_key:
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.3,
                api_key=openai_api_key,
            )
            self.chain = LLMChain(llm=self.llm, prompt=FRAUD_EXPLANATION_PROMPT)
        else:
            self.llm = None
            self.chain = None

    def predict(self, features: np.ndarray) -> dict:
        prob = self.model.predict_proba(features.reshape(1, -1))[0, 1]
        risk_score = int(prob * 100)

        shap_values = self.explainer.shap_values(features.reshape(1, -1))[0]
        feature_names = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
        feature_importance = sorted(
            zip(feature_names, shap_values, features),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        return {
            "risk_score": risk_score,
            "fraud_probability": round(float(prob), 4),
            "prediction": "FRAUD" if prob > 0.5 else "LEGIT",
            "top_features": [
                {"feature": f, "shap_value": round(float(s), 4), "value": round(float(v), 4)}
                for f, s, v in feature_importance[:10]
            ],
        }

    def explain(self, features: np.ndarray) -> dict:
        prediction = self.predict(features)

        if self.chain is None:
            prediction["explanation"] = self._rule_based_explanation(prediction)
            return prediction

        shap_text = "\n".join(
            f"- {f['feature']}: value={f['value']}, impact={f['shap_value']}"
            for f in prediction["top_features"][:5]
        )

        explanation = self.chain.run(
            transaction=json.dumps(prediction["top_features"][:5], indent=2),
            risk_score=prediction["risk_score"],
            top_features=", ".join(f["feature"] for f in prediction["top_features"][:5]),
            shap_values=shap_text,
        )

        prediction["explanation"] = explanation.strip()
        return prediction

    def _rule_based_explanation(self, prediction: dict) -> str:
        risk = prediction["risk_score"]
        top = prediction["top_features"][:3]

        if risk > 80:
            level = "HIGH RISK"
            action = "BLOCK"
        elif risk > 50:
            level = "MEDIUM RISK"
            action = "REVIEW"
        else:
            level = "LOW RISK"
            action = "ALLOW"

        drivers = ", ".join(f"{f['feature']} (impact: {f['shap_value']})" for f in top)

        return (
            f"{level} — Score: {risk}/100. "
            f"Primary risk drivers: {drivers}. "
            f"Recommended action: {action}."
        )
