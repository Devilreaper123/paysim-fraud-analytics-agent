# src/ml/inference.py
from __future__ import annotations
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.core.config import (
    LGBM_BUNDLE_PATH,
    MLP_STATE_PATH,
    PREPROC_PATH,
    DROP_COLS,
    TARGET_COL,
)

# ----- LightGBM bundle (preprocessor + model) -----

_lgbm_bundle = None


def _load_lgbm_bundle():
    global _lgbm_bundle
    if _lgbm_bundle is None:
        with open(LGBM_BUNDLE_PATH, "rb") as f:
            _lgbm_bundle = pickle.load(f)
    return _lgbm_bundle


def predict_proba_lgbm(transaction: dict) -> float:
    """
    Predict fraud probability with the LightGBM model.
    Input:  single transaction dict (Paysim schema).
    Output: float probability in [0, 1].
    """
    bundle = _load_lgbm_bundle()
    preproc = bundle["preprocessor"]
    lgb_model = bundle["model"]

    df = pd.DataFrame([transaction]).copy()

    # Drop non-feature columns
    for c in DROP_COLS:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)
    if TARGET_COL in df.columns:
        df.drop(columns=[TARGET_COL], inplace=True)

    # Ensure required columns exist for the fitted preprocessor
    # (training used 'step', so we guarantee it's present here)
    if "step" not in df.columns:
        df["step"] = transaction.get("step", 0)

    X_proc = preproc.transform(df)
    proba = lgb_model.predict(X_proc, num_iteration=lgb_model.best_iteration)[0]
    return float(proba)


# ----- PyTorch MLP model -----


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FraudMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


_mlp_model = None
_mlp_preproc = None
_input_dim_cached = None


def _load_mlp_bundle():
    global _mlp_model, _mlp_preproc, _input_dim_cached
    if _mlp_model is not None and _mlp_preproc is not None:
        return _mlp_model, _mlp_preproc

    # load preprocessor
    with open(PREPROC_PATH, "rb") as f:
        _mlp_preproc = pickle.load(f)

    state_dict = torch.load(MLP_STATE_PATH, map_location=device)
    # Take first linear layer weight: shape (hidden_dim, input_dim)
    first_weight = next(v for k, v in state_dict.items() if "net.0.weight" in k)
    _input_dim_cached = first_weight.shape[1]

    _mlp_model = FraudMLP(_input_dim_cached).to(device)
    _mlp_model.load_state_dict(state_dict)
    _mlp_model.eval()
    return _mlp_model, _mlp_preproc


def predict_proba_mlp(transaction: dict) -> float:
    """
    Predict fraud probability with the PyTorch MLP model.
    """
    model, preproc = _load_mlp_bundle()

    df = pd.DataFrame([transaction]).copy()
    for c in DROP_COLS:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)
    if TARGET_COL in df.columns:
        df.drop(columns=[TARGET_COL], inplace=True)

    # Same guard for the MLP pipeline, in case its preprocessor also expects 'step'
    if "step" not in df.columns:
        df["step"] = transaction.get("step", 0)

    X_proc = preproc.transform(df)
    if hasattr(X_proc, "toarray"):
        X_proc = X_proc.toarray()
    X_proc = torch.tensor(X_proc, dtype=torch.float32, device=device)

    with torch.no_grad():
        logits = model(X_proc).squeeze(1)
        prob = torch.sigmoid(logits).item()

    return float(prob)
