"""Prefect flow for data preparation, training, selection, and locked-test evaluation."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFECT_HOME = ROOT / ".prefect"
PREFECT_HOME.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("PREFECT_HOME", str(PREFECT_HOME))
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

from prefect import flow, task

from src.config import REPORTS_DIR, ensure_dirs
from src.utils import json_safe, write_json


@task(name="prepare-data", log_prints=True)
def prepare_data_task():
    from src.generate_data import generate_and_save
    from src.train import build_feature_store

    manifest = generate_and_save()
    feature_store = build_feature_store()
    manifest["feature_store"] = feature_store
    return manifest


@task(name="train-and-select", log_prints=True)
def train_task():
    from src.train import train_and_select

    return train_and_select()


@task(name="evaluate-locked-test", log_prints=True)
def evaluate_task():
    from src.evaluate import evaluate_locked_test

    return evaluate_locked_test()


@flow(name="lab-tat-delay-training", log_prints=True)
def lab_tat_flow():
    ensure_dirs()
    manifest = prepare_data_task()
    selection = train_task()
    metrics = evaluate_task()
    result = json_safe(
        {
            "flow": "lab-tat-delay-training",
            "v1_rows": manifest["versions"]["v1"]["rows"],
            "v2_rows": manifest["versions"]["v2"]["rows"],
            "v1_positive_rate": manifest["versions"]["v1"]["positive_rate"],
            "v2_positive_rate": manifest["versions"]["v2"]["positive_rate"],
            "feature_store": manifest["feature_store"],
            "selected_model": selection["selected_model"],
            "feature_set": selection["feature_set"],
            "validation_f1_macro": selection["validation_f1_macro"],
            "baseline_validation_f1_macro": selection["baseline_validation_f1_macro"],
            "registered_model": selection["registered_model"],
            "registered_version": selection["registered_version"],
            "locked_test_f1_macro": {
                "final_v1": metrics["final"]["v1"]["f1_macro"],
                "final_v2": metrics["final"]["v2"]["f1_macro"],
                "final_pooled": metrics["final"]["pooled"]["f1_macro"],
                "baseline_v1": metrics["baseline"]["v1"]["f1_macro"],
                "baseline_v2": metrics["baseline"]["v2"]["f1_macro"],
                "baseline_pooled": metrics["baseline"]["pooled"]["f1_macro"],
            },
        }
    )
    write_json(REPORTS_DIR / "workflow_result.json", result)
    print("Prefect flow complete")
    print(result)
    return result


if __name__ == "__main__":
    lab_tat_flow()
