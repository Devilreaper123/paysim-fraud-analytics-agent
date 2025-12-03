# mlflow_utils.py
import mlflow
from src.core.config import MLFLOW_EXPERIMENT_NAME

def init_mlflow():
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

def start_run(run_name: str):
    init_mlflow()
    return mlflow.start_run(run_name=run_name)

def log_params(params: dict):
    mlflow.log_params(params)

def log_metrics(metrics: dict):
    mlflow.log_metrics(metrics)

def log_artifact(path):
    mlflow.log_artifact(path)

def log_model(model, artifact_path: str):
    import mlflow.sklearn
    mlflow.sklearn.log_model(model, artifact_path=artifact_path)
