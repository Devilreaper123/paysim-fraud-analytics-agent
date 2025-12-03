# train_classical.py
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

from src.core.config import MODELS_DIR
from src.ml.data_prep import load_raw_data, get_feature_and_target, build_preprocessor, train_val_split
from src.core.mlflow_utils import start_run, log_params, log_metrics, log_model

def get_model_filename(model_type: str):
    return MODELS_DIR / f"primary_model_{model_type}.pkl"


def get_model(model_type: str):
    if model_type == "logreg":
        return LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs",
            n_jobs=-1,
        )
    elif model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=42,
        )
    # elif model_type == "gbdt":
    #     return GradientBoostingClassifier(
    #         n_estimators=300,
    #         learning_rate=0.05,
    #         max_depth=3,
    #         random_state=42,
    #     )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

def evaluate(y_true, y_proba, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    metrics = {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "f1": f1_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    return metrics

def train_and_log(model_type: str):
    df = load_raw_data()
    X, y, numeric_cols, categorical_cols = get_feature_and_target(df)
    X_train, X_val, y_train, y_val = train_val_split(X, y)

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    model = get_model(model_type)

    from sklearn.pipeline import Pipeline
    clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    with start_run(run_name=f"classical_{model_type}") as run:
        log_params({"model_type": model_type})
        log_params({"n_train": len(X_train), "n_val": len(X_val)})

        clf.fit(X_train, y_train)

        y_val_proba = clf.predict_proba(X_val)[:, 1]
        metrics = evaluate(y_val, y_val_proba)
        log_metrics(metrics)

        # Save model artifact with MLflow
        log_model(clf, artifact_path=f"primary_model_{model_type}")

        # Persist locally
        model_path = get_model_filename(model_type)
        with open(model_path, "wb") as f:
            pickle.dump(clf, f)

        print(f"Model trained and saved to {model_path}")
        print("Validation metrics:", metrics)

if __name__ == "__main__":
    for m in ["logreg", "random_forest", "gbdt"]:
        print(f"\n=== Training {m} model ===")
        train_and_log(m)
