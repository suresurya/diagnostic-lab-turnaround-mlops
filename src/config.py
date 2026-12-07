"""Paths, seeds, and column contracts shared by training and serving."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "splits"
FEATURE_STORE_DIR = ROOT / "feature_store"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MLFLOW_DIR = ROOT / "mlruns"

RAW_V1_PATH = RAW_DIR / "lab_tat_v1.csv"
RAW_V2_PATH = RAW_DIR / "lab_tat_v2.csv"
MANIFEST_PATH = DATA_DIR / "manifest.json"
FEATURE_STORE_PATH = FEATURE_STORE_DIR / "lab_tat_features.csv"
FEATURE_CATALOG_PATH = FEATURE_STORE_DIR / "feature_catalog.json"

FINAL_MODEL_PATH = MODELS_DIR / "final_pipeline.joblib"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_logreg.joblib"
SELECTION_PATH = MODELS_DIR / "selection.json"
FREEZE_PATH = MODELS_DIR / "FROZEN"

V1_SEED = 42
V2_SEED = 43
SPLIT_SEED = 21
V1_ROWS = 800
V2_ROWS = 400
MODEL_RANDOM_STATE = 21

ID_COLUMN = "record_id"
TARGET_COLUMN = "deadline_missed"
VERSION_COLUMN = "dataset_version"
SPLIT_COLUMN = "split"

RAW_COLUMNS = [
    "pending_samples",
    "test_complexity",
    "analyzer_availability",
    "staff_on_duty",
    "reagent_stock",
    "promised_turnaround",
    "recent_downtime",
    "urgent_batch",
]

RAW_EXPORT_COLUMNS = [ID_COLUMN, *RAW_COLUMNS, TARGET_COLUMN]
VERSIONS = ("v1", "v2")
SPLITS = ("train", "val", "test")

REGISTERED_MODEL_NAME = "lab_tat_deadline_classifier"
MLFLOW_EXPERIMENT = "lab_tat_turnaround"


def ensure_dirs() -> None:
    for path in (
        RAW_DIR,
        SPLIT_DIR,
        FEATURE_STORE_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        MLFLOW_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
