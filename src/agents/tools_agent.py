# tools_agent.py
from __future__ import annotations
from typing import Dict, Any
import json
import pickle

import pandas as pd
from langchain.tools import tool

from src.core.config import MODELS_DIR
from src.ml.inference import predict_proba_lgbm, predict_proba_mlp
from src.rag.rag_pipeline import retrieve_similar_transactions
from src.ml.inference import predict_proba_lgbm, predict_proba_mlp
from src.rag.rag_pipeline import retrieve_similar_transactions

@tool
def lgbm_fraud_tool(transaction: Dict[str, Any]) -> str:
    """
    Score a single transaction with the LightGBM fraud model.

    Input:
        transaction: dict in Paysim format (type, amount, balances, etc.)

    Output:
        JSON string with fields:
        - tool: "LGBM"
        - fraud_probability: float
        - fraud_label: 0/1
        - decision: "APPROVE" | "MANUAL_REVIEW" | "DECLINE"
    """
    proba = predict_proba_lgbm(transaction)
    label = int(proba >= 0.5)
    decision = (
        "DECLINE"
        if proba >= 0.9
        else "MANUAL_REVIEW"
        if proba >= 0.5
        else "APPROVE"
    )

    return json.dumps(
        {
            "tool": "LGBM",
            "fraud_probability": proba,
            "fraud_label": label,
            "decision": decision,
        }
    )

@tool
def mlp_fraud_tool(transaction: Dict[str, Any]) -> str:
    """
    Score a single transaction with the PyTorch MLP fraud model.

    Output JSON string, same schema as LGBM. If MLP is unavailable, returns
    decision='UNAVAILABLE' and an error message.
    """
    try:
        proba = predict_proba_mlp(transaction)
    except Exception as e:
        return json.dumps(
            {
                "tool": "MLP",
                "fraud_probability": None,
                "fraud_label": None,
                "decision": "UNAVAILABLE",
                "error": str(e),
            }
        )

    label = int(proba >= 0.5)
    decision = (
        "DECLINE"
        if proba >= 0.9
        else "MANUAL_REVIEW"
        if proba >= 0.5
        else "APPROVE"
    )

    return json.dumps(
        {
            "tool": "MLP",
            "fraud_probability": proba,
            "fraud_label": label,
            "decision": decision,
        }
    )


def rag_similar_tool(transaction: Dict[str, Any], top_k: int = 5) -> str:
    """
    Retrieve similar historical transactions from Paysim with TF-IDF RAG.

    Output JSON string:
        - tool: "RAG"
        - status: "ok" | "index_missing"
        - top_k: int
        - similar_transactions: list[dict]
        - error: optional error message
    """
    try:
        similar = retrieve_similar_transactions(transaction, top_k=top_k)
        return json.dumps(
            {
                "tool": "RAG",
                "status": "ok",
                "top_k": top_k,
                "similar_transactions": similar,
            }
        )
    except FileNotFoundError as e:
        return json.dumps(
            {
                "tool": "RAG",
                "status": "index_missing",
                "top_k": top_k,
                "similar_transactions": [],
                "error": str(e),
            }
        )


# ---------- Sklearn-based classical model tools (logreg, random forest) ----------

def _predict_with_sklearn_model(model_name: str, transaction: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load a sklearn Pipeline(preprocessor + model) and return fraud scoring details.
    Uses artifacts/models/primary_model_{model_name}.pkl.
    """
    model_path = MODELS_DIR / f"primary_model_{model_name}.pkl"
    with open(model_path, "rb") as f:
        clf = pickle.load(f)

    df = pd.DataFrame([transaction])
    proba = clf.predict_proba(df)[:, 1][0]
    label = int(proba >= 0.5)
    decision = (
        "DECLINE"
        if proba >= 0.9
        else "MANUAL_REVIEW"
        if proba >= 0.5
        else "APPROVE"
    )

    return {
        "model": model_name,
        "fraud_probability": float(proba),
        "fraud_label": label,
        "decision": decision,
    }


@tool
def logreg_fraud_tool(transaction: dict) -> dict:
    """
    Score a single transaction with the LOGISTIC REGRESSION fraud model.
    Returns: {model, fraud_probability, fraud_label, decision}
    """
    return _predict_with_sklearn_model("logreg", transaction)


@tool
def rf_fraud_tool(transaction: dict) -> dict:
    """
    Score a single transaction with the RANDOM FOREST fraud model.
    Returns: {model, fraud_probability, fraud_label, decision}
    """
    return _predict_with_sklearn_model("random_forest", transaction)
