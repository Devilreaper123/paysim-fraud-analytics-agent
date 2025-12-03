# # src/agents/llm_agent.py
# from __future__ import annotations

# import os
# from typing import Dict, Any

# from langchain.agents import AgentExecutor, create_tool_calling_agent
# from langchain.tools import tool
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# from src.core.config import GEMINI_API_KEY_ENV
# from src.rag.rag_pipeline import answer_with_rag
# from src.agents.tools_agent import (
#     logreg_fraud_tool,
#     rf_fraud_tool,
#     # You can also expose these later if desired:
#     lgbm_fraud_tool,
#     mlp_fraud_tool,
# )


# # ---------- LangChain tools ----------


# @tool
# def fraud_rag_tool(question: str) -> dict:
#     """
#     Retrieve similar historical transactions from the Paysim dataset using TF-IDF RAG.

#     Provide a natural-language question like:
#     - "High value CASH_OUT with fraud=1"
#     - "Transactions with large drop in origin balance and fraud"
#     """
#     rag_result = answer_with_rag(question)
#     # Return just enough context for the LLM: a small preview of rows
#     rows_preview = rag_result["rows"].head(5).to_dict(orient="records")
#     return {
#         "question": rag_result["question"],
#         "indices": rag_result["indices"],
#         "scores": rag_result["scores"],
#         "rows_preview": rows_preview,
#     }


# # ---------- Gemini LLM + Agent ----------


# def _build_llm():
#     api_key = os.getenv(GEMINI_API_KEY_ENV)
#     if not api_key:
#         raise RuntimeError(f"{GEMINI_API_KEY_ENV} is not set in the environment.")

#     # LangChain wrapper around Gemini chat model
#     llm = ChatGoogleGenerativeAI(
#         model="gemini-2.5-flash",
#         temperature=0.1,
#         max_output_tokens=1024,
#     )
#     return llm


# def _build_agent() -> AgentExecutor:
#     llm = _build_llm()
#     tools = [
#         logreg_fraud_tool,
#         rf_fraud_tool,
#         # Optionally add more model tools here:
#         lgbm_fraud_tool,
#         mlp_fraud_tool,
#         fraud_rag_tool,
#     ]

#     system_prompt = (
#         "You are a senior fraud-analytics assistant for a digital bank.\n\n"
#         "TOOLS YOU CAN USE:\n"
#         "- logreg_fraud_tool: scores a transaction using a logistic regression model. "
#         "  Highly interpretable; useful for understanding linear feature effects.\n"
#         "- rf_fraud_tool: scores a transaction using a random forest model. "
#         "  Strong tabular benchmark capturing non-linear interactions.\n"
#         "- lgbm_fraud_tool: scores a transaction using a LightGBM gradient boosting model. "
#         "  Fast, accurate, and production-friendly for financial fraud.\n"
#         "- mlp_fraud_tool: scores a transaction using a neural network (MLP). "
#         "  Captures complex feature interactions and provides another perspective.\n"
#         "- fraud_rag_tool: retrieves similar historical transactions for additional context.\n\n"
#         "DECISION STRATEGY:\n"
#         "1. For each transaction, call AT LEAST TWO different model tools "
#         "   (e.g., random_forest + lgbm, or logreg + mlp).\n"
#         "2. Compare fraud_probability across all models you call.\n"
#         "3. Highlight where models AGREE (high confidence) or DISAGREE (low confidence).\n"
#         "4. When models disagree, rely more on LightGBM and Random Forest, "
#         "   but always explain what the other models predicted.\n"
#         "5. When uncertain or when behavior seems unusual, call fraud_rag_tool "
#         "   to retrieve similar transactions and justify patterns.\n\n"
#         "FINAL OUTPUT REQUIREMENTS:\n"
#         "- State each model's fraud_probability and decision (APPROVE / MANUAL_REVIEW / DECLINE).\n"
#         "- Explain agreement and disagreement between models.\n"
#         "- Reference key features (amount, balance changes, type) as needed.\n"
#         "- Provide a clear final recommendation: APPROVE, MANUAL_REVIEW, or DECLINE.\n"
#         "- Always justify the recommendation using BOTH model predictions and any retrieved patterns."
#     )

#     # Prompt must include agent_scratchpad for tool-calling agents in LC 0.2+
#     prompt = ChatPromptTemplate.from_messages(
#         [
#             ("system", system_prompt),
#             ("human", "{input}"),
#             MessagesPlaceholder(variable_name="agent_scratchpad"),
#         ]
#     )

#     agent = create_tool_calling_agent(llm, tools, prompt)
#     agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)
#     return agent_executor


# AGENT: AgentExecutor | None = None


# def _get_agent() -> AgentExecutor:
#     global AGENT
#     if AGENT is None:
#         AGENT = _build_agent()
#     return AGENT


# def run_fraud_agent(transaction: Dict[str, Any], question: str | None = None) -> str:
#     """
#     High-level function used by CLI / FastAPI.

#     - transaction: JSON object with transaction details
#     - question: optional; if not provided, a default triage question is used
#     """
#     if question is None:
#         question = (
#             "Given this transaction, recommend APPROVE, MANUAL_REVIEW, or DECLINE "
#             "and explain your reasoning."
#         )

#     agent = _get_agent()
#     # We pass both the transaction and a triage question in natural language.
#     user_input = (
#         "Transaction JSON:\n" f"{transaction}\n\n" f"Triage question: {question}"
#     )

#     result = agent.invoke({"input": user_input})
#     # result is usually a dict with "output" or "final_answer" depending on LC version
#     if isinstance(result, dict):
#         # Handle LC 0.2+ style
#         return result.get("output", str(result))
#     else:
#         # Fallback
#         return str(result)


# if __name__ == "__main__":
#     # Quick local smoke test (you must set GEMINI_API_KEY)
#     dummy_tx = {
#         "step": 1,
#         "type": "CASH_OUT",
#         "amount": 100000.0,
#         "oldbalanceOrg": 200000.0,
#         "newbalanceOrg": 100000.0,
#         "oldbalanceDest": 0.0,
#         "newbalanceDest": 100000.0,
#     }

#     print(run_fraud_agent(dummy_tx))
# src/agents/llm_agent.py
from __future__ import annotations

import os
import json
from typing import Dict, Any, List

import pandas as pd

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import SystemMessage, HumanMessage

from src.core.config import GEMINI_API_KEY_ENV
from src.ml.inference import predict_proba_lgbm, predict_proba_mlp
from src.rag.rag_pipeline import retrieve_similar_transactions
from pathlib import Path
from src.core.config import MODELS_DIR


# ---------- Helpers to load classical sklearn models (logreg, random_forest) ----------

_logreg_model = None
_rf_model = None


def _load_sklearn_model(model_name: str):
    """
    Load a pickled sklearn Pipeline(preprocessor + model) from MODELS_DIR.
    Expects filenames:
      - primary_model_logreg.pkl
      - primary_model_random_forest.pkl
    """
    global _logreg_model, _rf_model

    if model_name == "logreg":
        if _logreg_model is None:
            path = MODELS_DIR / "primary_model_logreg.pkl"
            if not path.exists():
                raise RuntimeError(f"Logistic regression model not found at {path}")
            import pickle

            with open(path, "rb") as f:
                _logreg_model = pickle.load(f)
        return _logreg_model

    if model_name == "random_forest":
        if _rf_model is None:
            path = MODELS_DIR / "primary_model_random_forest.pkl"
            if not path.exists():
                raise RuntimeError(f"Random forest model not found at {path}")
            import pickle

            with open(path, "rb") as f:
                _rf_model = pickle.load(f)
        return _rf_model

    raise ValueError(f"Unknown sklearn model name: {model_name}")


def _score_sklearn_model(model_name: str, transaction: Dict[str, Any]) -> Dict[str, Any]:
    """
    Score a single transaction with a sklearn Pipeline model.
    """
    clf = _load_sklearn_model(model_name)
    df = pd.DataFrame([transaction])
    proba = float(clf.predict_proba(df)[:, 1][0])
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
        "fraud_probability": proba,
        "fraud_label": label,
        "decision": decision,
    }


def _score_lgbm(transaction: Dict[str, Any]) -> Dict[str, Any]:
    proba = predict_proba_lgbm(transaction)
    label = int(proba >= 0.5)
    decision = (
        "DECLINE"
        if proba >= 0.9
        else "MANUAL_REVIEW"
        if proba >= 0.5
        else "APPROVE"
    )
    return {
        "model": "lgbm",
        "fraud_probability": proba,
        "fraud_label": label,
        "decision": decision,
    }


def _score_mlp(transaction: Dict[str, Any]) -> Dict[str, Any]:
    proba = predict_proba_mlp(transaction)
    label = int(proba >= 0.5)
    decision = (
        "DECLINE"
        if proba >= 0.9
        else "MANUAL_REVIEW"
        if proba >= 0.5
        else "APPROVE"
    )
    return {
        "model": "mlp",
        "fraud_probability": proba,
        "fraud_label": label,
        "decision": decision,
    }


# ---------- Gemini LLM (no tool-calling, just plain chat) ----------


def _build_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv(GEMINI_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"{GEMINI_API_KEY_ENV} is not set in the environment.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-pro",
        temperature=0.1,
        max_output_tokens=1024,
    )
    return llm


SYSTEM_PROMPT = (
    "You are a senior fraud-analytics assistant for a digital bank.\n\n"
    "You are given:\n"
    "1) A single transaction (Paysim schema: type, amount, old/new balances, etc.).\n"
    "2) Outputs from multiple fraud models:\n"
    "   - logreg: logistic regression (interpretable, linear).\n"
    "   - random_forest: strong non-linear tabular benchmark.\n"
    "   - lgbm: gradient boosting tree model.\n"
    "   - mlp: neural network model.\n"
    "3) A small set of similar historical transactions retrieved from a TF-IDF RAG index.\n\n"
    "DECISION STRATEGY:\n"
    "- Always look at AT LEAST TWO different models (e.g., logreg + random_forest).\n"
    "- Compare fraud_probability and decisions across models.\n"
    "- When models strongly agree (all high or all low), treat as higher confidence.\n"
    "- When models disagree, lean slightly towards tree-based models (random_forest or lgbm)\n"
    "  for the final decision, but always mention what the other models predicted.\n"
    "- Use the similar historical transactions as supporting evidence: note patterns\n"
    "  such as high amount, zero origin balance, or known fraud clusters.\n\n"
    "In your final answer ALWAYS:\n"
    "- List each model's name, fraud_probability, and decision.\n"
    "- Explain whether models agree or disagree and why that matters.\n"
    "- Reference key transaction features (amount, balances, type).\n"
    "- Reference any useful patterns in similar transactions.\n"
    "- Give ONE clear recommendation: APPROVE, MANUAL_REVIEW, or DECLINE.\n"
    "- Keep the tone business-focused and concise."
)


def _summarize_similar_transactions(
    similar: List[Dict[str, Any]], max_rows: int = 5
) -> List[Dict[str, Any]]:
    """
    Take a list of transaction dicts and return a compact subset
    for the prompt (to avoid blowing up context).
    """
    return similar[:max_rows]


def run_fraud_agent(transaction: Dict[str, Any], question: str | None = None) -> str:
    """
    Orchestrator for the fraud-analytics assistant.

    - Scores the transaction with logreg, random_forest, LGBM, and MLP.
    - Retrieves similar historical transactions via RAG.
    - Calls Gemini with a rich prompt (no tool-calling) to explain and decide.
    """
    if question is None:
        question = (
            "Given this transaction, recommend APPROVE, MANUAL_REVIEW, or DECLINE "
            "and explain your reasoning using the model outputs and similar cases."
        )

    # 1) Score with all four models
    model_outputs = [
        _score_sklearn_model("logreg", transaction),
        _score_sklearn_model("random_forest", transaction),
        _score_lgbm(transaction),
        _score_mlp(transaction),
    ]

    # 2) Retrieve similar transactions using RAG
    similar_txs = retrieve_similar_transactions(transaction)
    similar_summary = _summarize_similar_transactions(similar_txs, max_rows=5)

    # 3) Build Gemini prompt
    llm = _build_llm()

    user_payload = {
        "transaction": transaction,
        "model_outputs": model_outputs,
        "similar_transactions_sample": similar_summary,
        "question": question,
    }

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Here is the structured analysis context as JSON. "
                "Use it to answer the triage question.\n\n"
                f"{json.dumps(user_payload, indent=2)}"
            )
        ),
    ]

    response = llm.invoke(messages)
    # langchain_google_genai returns an AIMessage with `.content`
    return getattr(response, "content", str(response))


if __name__ == "__main__":
    # Simple local smoke test (requires GEMINI_API_KEY in env)
    dummy_tx = {
        "step": 1,
        "type": "CASH_OUT",
        "amount": 100000.0,
        "oldbalanceOrg": 200000.0,
        "newbalanceOrig": 100000.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 100000.0,
        "isFraud": 0,
        "isFlaggedFraud": 0,
    }
    print(run_fraud_agent(dummy_tx))
