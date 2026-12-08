# FraudSense AI

Credit card fraud detection with explainable outputs. XGBoost does the classification, SHAP explains every decision, and a LangChain layer turns the SHAP values into plain-language explanations a compliance officer can read.

Trained on the Kaggle credit card dataset: 284,807 transactions, 492 frauds — a 0.17% fraud rate, which makes class imbalance the central problem of the project.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![LangChain](https://img.shields.io/badge/LangChain-0.1-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-teal)

## Live demo

**[Live Dashboard](https://fatmanure.github.io/fraudsense-ai/)** · [API version on HuggingFace](https://fatmanurert-fraudsense-ai.hf.space) *(free tier — may take a minute to wake)*

## Architecture

```
Dashboard (HTML/JS)  —  live stream, SHAP charts, risk meter
        |
FastAPI backend      —  /predict, /stream, /explain
        |
XGBoost  ·  SHAP TreeExplainer  ·  LangChain explainer
        |
Kaggle credit card dataset (284,807 transactions)
```

## What it does

- **XGBoost classifier** with `scale_pos_weight` for the 577:1 class imbalance. ROC-AUC 0.9769 on the held-out test set, 5-fold cross-validated.
- **SHAP explainability** — per-transaction feature contributions via TreeExplainer; V14, V17 and V12 come out as the dominant risk drivers.
- **LLM explanations** — LangChain turns SHAP output into a short written risk assessment with a BLOCK / REVIEW / ALLOW recommendation. Falls back to a rule-based explanation when no LLM is available.
- **FastAPI backend + dashboard** — model inference, SHAP features and a simulated transaction stream for the demo UI.

## Run it

```bash
pip install -r requirements.txt
python src/train_model.py        # trains and saves model + metrics
uvicorn src.api:app --reload     # serves the API and dashboard
```
