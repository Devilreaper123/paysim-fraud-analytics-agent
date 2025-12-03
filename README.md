# 🔍 Fraud Detection Agent — Multi‑Model + RAG + Gemini

<p align="center">

  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Models-LogReg%20%7C%20RF%20%7C%20GBDT-purple?logo=scikitlearn&logoColor=white" alt="Models">
  <img src="https://img.shields.io/badge/RAG-TF--IDF%20%7C%20Similarity%20Search-9cf?logo=weaviate&logoColor=white" alt="RAG">
  <img src="https://img.shields.io/badge/LLM-Gemini%202.0%20Pro-00b2ff?logo=google&logoColor=white" alt="Gemini">
  <img src="https://img.shields.io/badge/API-FastAPI%20Coming%20Soon-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Explainability-Feature%20Importance%20%7C%20Top%20Drivers-green?logo=readthedocs&logoColor=white" alt="Explainability">
  <img src="https://img.shields.io/badge/Logging-Structured%20%7C%20Request%20Logs-lightgrey?logo=logstash&logoColor=white" alt="Logging">

</p>

---

## 🚀 Project Overview

This repository contains a **production‑ready fraud‑detection agent** powered by:

### ✅ Ensemble ML Models  
- **Logistic Regression (LogReg)** — interpretable baseline  
- **Random Forest (RF)** — strong nonlinear benchmark  
- **LightGBM (LGBM)** — optional high‑performance fraud scorer  
- **PyTorch MLP** — deep learning tabular model  

Each model is exposed to the agent through **LangChain Tools**, enabling *multi‑model agreement checking*.

---

## 🧠 RAG Pipeline (TF‑IDF Similarity Search)

A lightweight but extremely effective RAG pipeline is used to retrieve:

- Similar transactions  
- Historical fraud patterns  
- Anomaly‑adjacent behavior  

Files produced after building the RAG index:

```
artifacts/
 ├── paysim_rag_index.npz
 ├── paysim_rag_vectorizer.pkl
 └── paysim_rag_meta.json
```

Agent uses this as contextual evidence during fraud decisions.

---

## 🤖 Gemini‑Powered Fraud Analytics Assistant

Gemini 2.0 Pro is used for:

- Decision reasoning  
- Model comparison  
- Risk narrative generation  
- Natural‑language explanations  

The agent **must use at least two models + RAG** before producing a final recommendation  
(APPROVE / MANUAL_REVIEW / DECLINE).

---

## 🏗️ Architecture

```
src/
 ├── ml/
 │    ├── train_classical.py      → trains LogReg, RF, GBDT
 │    ├── inference.py            → LGBM + MLP inference
 │    └── data_prep.py
 ├── rag/
 │    └── rag_pipeline.py         → TF-IDF RAG
 ├── agents/
 │    ├── tools_agent.py          → Model tools (logreg, rf, lgbm, mlp, rag)
 │    └── llm_agent.py            → Gemini agent
 └── core/
      ├── config.py
      └── run_agent.py
```

---

## 📦 Installation

```bash
pip install -r requirements.txt
```

Set your Gemini API key:

```bash
export GEMINI_API_KEY="your-key"
```

---

## 🧪 Quick Demo

```bash
python -m src.core.run_agent
```

You will see a complete multi‑model scoring and decision explanation.

---

## 📘 Training the Models

```bash
python -m src.ml.train_classical
```

This trains:

- logistic regression  
- random forest  
- gradient boosting  

and logs metrics with MLflow (optional).

---

## 📌 TODO (Coming Soon)

### 🔜 FastAPI Inference Server  
A production API with:
- `/predict`  
- `/rag`  
- `/agent`  

### 🔜 Docker Compose Support  
Full containerized pipeline.

---

## 📝 License
MIT License.

---

# ✨ Summary

This project is an end‑to‑end **Fraud Detection Intelligence Stack** combining:

- multiple ML models  
- TF‑IDF RAG  
- Gemini LLM reasoning  
- LangChain tool calling  

FastAPI integration will be added next to expose the agent & model predictions as real‑time REST endpoints.

---

Enjoy the project — contributions welcome! 🚀
