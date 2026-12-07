"""Load the frozen pipeline for the API and the batch scorer."""

import joblib

from src.config import FINAL_MODEL_PATH

_MODEL = None


def load_frozen_model():
    global _MODEL
    if _MODEL is None:
        import src.features  # noqa: F401  (required so joblib can resolve the transformer)
        import src.modeling  # noqa: F401

        if not FINAL_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Frozen model is missing at {FINAL_MODEL_PATH}. Run the Prefect training flow first."
            )
        _MODEL = joblib.load(FINAL_MODEL_PATH)
    return _MODEL
