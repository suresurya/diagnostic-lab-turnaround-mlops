"""Frozen-model service for laboratory deadline risk."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import RAW_COLUMNS
from src.serving import load_frozen_model
from src.utils import read_json
from src.validation import InputError, validate_record
from src.config import FREEZE_PATH, SELECTION_PATH

app = FastAPI(title="Laboratory Turnaround Deadline API", version="1.0.0")


class SampleRequest(BaseModel):
    pending_samples: float = Field(..., examples=[20])
    test_complexity: float = Field(..., examples=[3])
    analyzer_availability: float = Field(..., examples=[90])
    staff_on_duty: float = Field(..., examples=[8])
    reagent_stock: float = Field(..., examples=[80])
    promised_turnaround: float = Field(..., examples=[120])
    recent_downtime: float = Field(..., examples=[10])
    urgent_batch: float = Field(..., examples=[0])


def _result_label(prediction: int) -> str:
    return "Deadline at Risk" if prediction == 1 else "On Schedule"


@app.get("/health")
def health():
    load_frozen_model()
    payload = {"status": "ok", "frozen": FREEZE_PATH.exists()}
    if SELECTION_PATH.exists():
        selection = read_json(SELECTION_PATH)
        payload["model"] = selection.get("selected_model")
        payload["feature_set"] = selection.get("feature_set")
        payload["registered_model"] = selection.get("registered_model")
        payload["registered_version"] = selection.get("registered_version")
    return payload


@app.post("/predict")
def predict(sample: SampleRequest):
    record = sample.model_dump()
    try:
        validate_record(record)
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    frame = pd.DataFrame([record], columns=RAW_COLUMNS)
    prediction = int(load_frozen_model().predict(frame)[0])
    return {"prediction": prediction, "result": _result_label(prediction)}
