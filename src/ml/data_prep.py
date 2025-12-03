# data_prep.py
from typing import Tuple, List, Optional
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from src.core.config import PAYSIM_CSV_PATH, TARGET_COL, DROP_COLS, FEATURE_COLS

def load_raw_data() -> pd.DataFrame:
    df = pd.read_csv(PAYSIM_CSV_PATH)
    return df

def get_feature_and_target(
    df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    df = df.copy()

    # Drop explicit columns
    for c in DROP_COLS:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in data")

    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    if FEATURE_COLS is not None:
        X = X[FEATURE_COLS]

    # Separate numeric and categorical
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    return X, y, numeric_cols, categorical_cols

def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str]
) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor

def train_val_split(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42
):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
