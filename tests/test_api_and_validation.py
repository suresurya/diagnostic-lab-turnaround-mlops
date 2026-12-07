"""Valid and invalid input tests for FastAPI serving, validation, and predict.py."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import predict as cli_predict
from api.main import app
from src.config import FINAL_MODEL_PATH, RAW_COLUMNS

HIGH_RISK_SAMPLE = {
    "pending_samples": 168,
    "test_complexity": 9.2,
    "analyzer_availability": 45,
    "staff_on_duty": 3,
    "reagent_stock": 18,
    "promised_turnaround": 40,
    "recent_downtime": 75,
    "urgent_batch": 1,
}

LOW_RISK_SAMPLE = {
    "pending_samples": 6,
    "test_complexity": 2.0,
    "analyzer_availability": 97,
    "staff_on_duty": 11,
    "reagent_stock": 92,
    "promised_turnaround": 210,
    "recent_downtime": 4,
    "urgent_batch": 0,
}


def test_api_health_and_valid_predictions():
    if not FINAL_MODEL_PATH.exists():
        pytest.skip("Frozen model artifact is not present yet.")
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["frozen"] is True

    high_res = client.post("/predict", json=HIGH_RISK_SAMPLE)
    assert high_res.status_code == 200
    assert high_res.json()["prediction"] == 1
    assert high_res.json()["result"] == "Deadline at Risk"

    low_res = client.post("/predict", json=LOW_RISK_SAMPLE)
    assert low_res.status_code == 200
    assert low_res.json()["prediction"] == 0
    assert low_res.json()["result"] == "On Schedule"


def test_api_rejects_negative_sample_count_and_availability_above_100():
    client = TestClient(app)

    neg_samples = {**LOW_RISK_SAMPLE, "pending_samples": -5}
    res_neg = client.post("/predict", json=neg_samples)
    assert res_neg.status_code == 422
    assert "negative" in res_neg.json()["detail"].lower()

    high_avail = {**LOW_RISK_SAMPLE, "analyzer_availability": 105}
    res_avail = client.post("/predict", json=high_avail)
    assert res_avail.status_code == 422
    assert "100" in res_avail.json()["detail"]


def test_predict_cli_valid_and_invalid(tmp_path):
    if not FINAL_MODEL_PATH.exists():
        pytest.skip("Frozen model artifact is not present yet.")

    valid_csv = tmp_path / "valid.csv"
    out_csv = tmp_path / "preds.csv"
    pd.DataFrame(
        [
            {"record_id": "T-1", **HIGH_RISK_SAMPLE},
            {"record_id": "T-2", **LOW_RISK_SAMPLE},
        ]
    ).to_csv(valid_csv, index=False)

    scored = cli_predict.score_file(str(valid_csv), str(out_csv))
    assert list(scored.columns) == ["record_id", "prediction"]
    assert scored["record_id"].tolist() == ["T-1", "T-2"]
    assert scored["prediction"].tolist() == [1, 0]
    assert out_csv.exists()

    invalid_csv = tmp_path / "invalid.csv"
    pd.DataFrame(
        [{"record_id": "T-BAD", **{**LOW_RISK_SAMPLE, "analyzer_availability": 120}}]
    ).to_csv(invalid_csv, index=False)
    with pytest.raises(SystemExit):
        cli_predict.score_file(str(invalid_csv), str(tmp_path / "bad_out.csv"))
