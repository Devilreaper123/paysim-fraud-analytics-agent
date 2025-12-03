# src/rag/rag_pipeline.py
from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

from src.core.config import (
    PAYSIM_CSV_PATH,
    RAG_INDEX_PATH,
    RAG_VECTORIZER_PATH,
    RAG_META_PATH,
    TOP_K_RAG,
)


def _row_to_text(row: pd.Series) -> str:
    # Compact text representation of a transaction
    # NOTE: Paysim columns are: oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest
    return (
        f"type {row['type']} amount {row['amount']:.2f} "
        f"orig_before {row['oldbalanceOrg']:.2f} orig_after {row['newbalanceOrig']:.2f} "
        f"dest_before {row['oldbalanceDest']:.2f} dest_after {row['newbalanceDest']:.2f} "
        f"isFraud {row['isFraud']}"
    )


def build_rag_index(sample_frac: float = 0.2, random_state: int = 42):
    """
    Build a TF-IDF index over a sample of the Paysim dataset.
    """
    df = pd.read_csv(PAYSIM_CSV_PATH)
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=random_state)

    texts = df.apply(_row_to_text, axis=1).tolist()
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)

    # Save TF-IDF matrix and vectorizer
    RAG_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(RAG_INDEX_PATH, X)
    with open(RAG_VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    meta = {
        "n_docs": len(df),
        "indices": df.index.tolist(),
    }
    with open(RAG_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    print(f"[RAG] Built index for {len(df)} transactions.")
    print(f"[RAG] Index path: {RAG_INDEX_PATH}")
    print(f"[RAG] Vectorizer path: {RAG_VECTORIZER_PATH}")
    print(f"[RAG] Meta path: {RAG_META_PATH}")


def _load_index():
    X = sparse.load_npz(RAG_INDEX_PATH)
    with open(RAG_VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    with open(RAG_META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return X, vectorizer, meta


def retrieve_similar_transactions(
    transaction: Dict[str, Any],
    top_k: int = TOP_K_RAG,
) -> List[Dict[str, Any]]:
    """
    Given a transaction dict, return top_k similar transactions from Paysim
    using TF-IDF RAG.
    """
    # Lazy load
    X, vectorizer, meta = _load_index()
    df_all = pd.read_csv(PAYSIM_CSV_PATH)

    # Build query text
    temp_row = pd.Series(transaction)

    # Ensure required keys exist with fallbacks
    for col in [
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
    ]:
        if col not in temp_row:
            # Reasonable defaults for missing numeric columns
            if col in {"amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"}:
                temp_row[col] = 0.0
            elif col == "type":
                temp_row[col] = "PAYMENT"
            elif col == "isFraud":
                temp_row[col] = 0

    q_text = _row_to_text(temp_row)

    q_vec = vectorizer.transform([q_text])
    sims = cosine_similarity(q_vec, X)[0]
    idx = np.argsort(sims)[::-1][:top_k]

    # Map to original row indices
    row_indices = [meta["indices"][i] for i in idx]
    rows = df_all.loc[row_indices]

    return rows.to_dict(orient="records")


# Optional helper used by fraud_rag_tool
def answer_with_rag(question: str) -> Dict[str, Any]:
    """
    Very simple helper that ignores question parsing for now and just
    returns a generic slice of high-similarity transactions to the concept
    of 'fraud' (could be extended with NLP later).
    """
    # For now, we approximate by constructing a synthetic "fraud-like" query.
    pseudo_tx = {
        "type": "CASH_OUT",
        "amount": 100000.0,
        "oldbalanceOrg": 200000.0,
        "newbalanceOrig": 100000.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 100000.0,
        "isFraud": 1,
    }

    sims = retrieve_similar_transactions(pseudo_tx, top_k=TOP_K_RAG)
    # Wrap in a simple structure so the tool can decide what to show
    df = pd.DataFrame(sims)
    return {
        "question": question,
        "rows": df,
        "indices": list(df.index),
        "scores": [],  # could be extended to return actual similarity scores
    }


if __name__ == "__main__":
    # Build RAG index when run as a module:
    build_rag_index(sample_frac=1.0)
