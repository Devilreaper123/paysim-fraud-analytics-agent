# run_agent.py
import json
import random
from pathlib import Path

from src.agents.llm_agent import run_fraud_agent
from src.core.config import PAYSIM_CSV_PATH

import warnings

# Silence sklearn version mismatch warnings
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# Silence all sklearn FutureWarnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Silence PyTorch pickle warning
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")

# Silence all user warnings (optional)
warnings.filterwarnings("ignore", category=UserWarning)

def load_random_transaction() -> dict:
    """Pick a random row from the Paysim CSV and convert it to a dict."""
    import pandas as pd

    df = pd.read_csv(PAYSIM_CSV_PATH)
    row = df.sample(1, random_state=random.randint(0, 10_000)).iloc[0]
    tx = row.to_dict()

    # float-ify some numpy types for nicer printing
    for k, v in tx.items():
        if hasattr(v, "item"):
            tx[k] = v.item()
    return tx


def main():
    tx = load_random_transaction()

    print("=== Transaction ===")
    print(json.dumps(tx, indent=2, default=str))
    print()

    question = (
        "Should we APPROVE, DECLINE, or send this for MANUAL_REVIEW? "
        "Explain your reasoning clearly for a risk analyst."
    )

    print("=== Agent Response ===")
    answer = run_fraud_agent(tx, question)
    print(answer)


if __name__ == "__main__":
    main()
