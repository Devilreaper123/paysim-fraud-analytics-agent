# api.py
import pickle
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.agents.llm_agent import run_fraud_agent
from src.core.config import MODELS_DIR
from src.rag.rag_pipeline import answer_with_rag

MODEL_PATH = MODELS_DIR / "primary_model.pkl"

app = FastAPI(
    title="Enterprise AI – Predictive & LLM Service",
    version="0.1.0",
)

# ---------- Pydantic schemas ----------

class PredictRequest(BaseModel):
    records: List[dict] = Field(
        ..., description="List of JSON objects, each representing a row with feature_name: value"
    )

class PredictResponse(BaseModel):
    probabilities: List[float]
    predictions: List[int]

class RAGRequest(BaseModel):
    question: str
    text_cols: Optional[List[str]] = None

class RAGResponse(BaseModel):
    question: str
    answer: str
    indices: List[int]
    scores: List[float]
    preview: List[dict]

# ---------- Model loading ----------

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. "
            f"Train the model first by running `python train_classical.py`."
        )
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)
    return clf

model = None

@app.on_event("startup")
def startup_event():
    global model
    model = load_model()
    print("Model loaded and API is ready.")

# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict/classical", response_model=PredictResponse)
def predict_classical(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    if len(req.records) == 0:
        raise HTTPException(status_code=400, detail="No records provided")

    df = pd.DataFrame(req.records)
    try:
        proba = model.predict_proba(df)[:, 1]
        preds = (proba >= 0.5).astype(int)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

    return PredictResponse(
        probabilities=proba.tolist(),
        predictions=preds.tolist(),
    )

class AgentRequest(BaseModel):
    transaction: dict
    question: str | None = (
        "Given this transaction, recommend APPROVE, MANUAL_REVIEW, or DECLINE "
        "and explain your reasoning."
    )


class AgentResponse(BaseModel):
    answer: str


@app.post("/agent/triage", response_model=AgentResponse)
def agent_triage(req: AgentRequest):
    """
    LLM + agent workflow endpoint.

    - Uses the trained Paysim fraud model via fraud_model_tool
    - Uses the TF-IDF RAG index via fraud_rag_tool
    - Gemini (via LangChain) stitches everything together into a decision + explanation
    """
    try:
        answer = run_fraud_agent(req.transaction, req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent failed: {str(e)}")

    return AgentResponse(answer=answer)
