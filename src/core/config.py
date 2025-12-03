from pathlib import Path
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()
# Base directories
BASE_DIR = Path(__file__).resolve().parents[1].parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
PREPROC_DIR = ARTIFACTS_DIR / "preprocessors"
# Paths to data and models
PAYSIM_CSV_PATH = DATA_DIR / "PS_20174392719_1491204439457_log.csv"

LGBM_BUNDLE_PATH = MODELS_DIR / "paysim_lgbm_model.pkl"   # preprocessor + LightGBM booster
MLP_STATE_PATH   = MODELS_DIR / "paysim_mlp_state_dict.pt"
PREPROC_PATH     = PREPROC_DIR / "paysim_preprocessor.pkl"
MLFLOW_EXPERIMENT_NAME = "fraud_detection_experiment using Paysim dataset"
# Fraud target / drop columns (must match how you trained)
TARGET_COL = "isFraud"
DROP_COLS = ["nameOrig", "nameDest", "isFlaggedFraud", "step"]
FEATURE_COLS = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]

# RAG index files (TF-IDF)
RAG_INDEX_PATH      = ARTIFACTS_DIR / "paysim_rag_index.npz"
RAG_VECTORIZER_PATH = ARTIFACTS_DIR / "paysim_rag_vectorizer.pkl"
RAG_META_PATH       = ARTIFACTS_DIR / "paysim_rag_meta.json"

TOP_K_RAG = 5

GEMINI_API_KEY_ENV = "GOOGLE_API_KEY"      # <–– this is the env var name
GEMINI_MODEL_NAME  = "gemini-2.5-flash"
