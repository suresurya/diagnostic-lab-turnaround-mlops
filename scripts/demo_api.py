"""Call /health and /predict with an HTTP client. This does not open Swagger."""

import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "api_demo.json"
BASE_URL = "http://127.0.0.1:8000"

HIGH_RISK = {
    "pending_samples": 168,
    "test_complexity": 9.2,
    "analyzer_availability": 45,
    "staff_on_duty": 3,
    "reagent_stock": 18,
    "promised_turnaround": 40,
    "recent_downtime": 75,
    "urgent_batch": 1,
}
LOW_RISK = {
    "pending_samples": 6,
    "test_complexity": 2.0,
    "analyzer_availability": 97,
    "staff_on_duty": 11,
    "reagent_stock": 92,
    "promised_turnaround": 210,
    "recent_downtime": 4,
    "urgent_batch": 0,
}
INVALID = {**LOW_RISK, "pending_samples": -5}
INVALID_AVAILABILITY = {**LOW_RISK, "analyzer_availability": 105}


def _record(response: httpx.Response, request):
    try:
        body = response.json()
    except json.JSONDecodeError:
        body = {"raw": response.text}
    return {"request": request, "status_code": response.status_code, "body": body}


def main() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=30) as client:
        health = client.get("/health")
        valid_high = client.post("/predict", json=HIGH_RISK)
        valid_low = client.post("/predict", json=LOW_RISK)
        invalid = client.post("/predict", json=INVALID)
        invalid_availability = client.post("/predict", json=INVALID_AVAILABILITY)
    payload = {
        "client": "httpx",
        "base_url": BASE_URL,
        "health": _record(health, None),
        "valid_prediction_1": _record(valid_high, HIGH_RISK),
        "valid_prediction_2": _record(valid_low, LOW_RISK),
        "invalid_prediction": _record(invalid, INVALID),
        "invalid_availability_prediction": _record(invalid_availability, INVALID_AVAILABILITY),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if health.status_code != 200 or valid_high.status_code != 200 or valid_low.status_code != 200:
        raise SystemExit("Expected health and both valid predictions to return HTTP 200")
    if invalid.status_code != 422 or invalid_availability.status_code != 422:
        raise SystemExit("Expected invalid requests to return HTTP 422")
    if valid_high.json()["result"] != "Deadline at Risk":
        raise SystemExit("High-pressure sample was not classed as Deadline at Risk")
    if valid_low.json()["result"] != "On Schedule":
        raise SystemExit("Low-pressure sample was not classed as On Schedule")


if __name__ == "__main__":
    main()
