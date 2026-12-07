import os
import json
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class LabFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, feature_set="full_engineered"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_out = X.copy()
        if "record_id" in X_out.columns:
            X_out = X_out.drop(columns=["record_id"])
        if "deadline_missed" in X_out.columns:
            X_out = X_out.drop(columns=["deadline_missed"])

        pending_samples = X_out["pending_samples"]
        staff_on_duty = X_out["staff_on_duty"]
        analyzer_availability = X_out["analyzer_availability"]
        promised_turnaround = X_out["promised_turnaround"]
        recent_downtime = X_out["recent_downtime"]
        test_complexity = X_out["test_complexity"]

        X_out["queue_pressure_per_staff"] = pending_samples / np.maximum(staff_on_duty, 1.0)
        X_out["effective_capacity"] = (analyzer_availability / 100.0) * staff_on_duty
        X_out["effective_turnaround_budget"] = np.maximum(promised_turnaround - recent_downtime, 1.0)
        X_out["complexity_queue_load"] = (pending_samples * test_complexity) / np.maximum(analyzer_availability, 1.0)

        if self.feature_set == "base_only":
            base_cols = [
                "pending_samples", "test_complexity", "analyzer_availability",
                "staff_on_duty", "promised_turnaround", "recent_downtime", "urgent_batch"
            ]
            cols_to_keep = [c for c in base_cols if c in X_out.columns]
            return X_out[cols_to_keep]
        elif self.feature_set == "base_plus_capacity":
            base_plus_cols = [
                "pending_samples", "test_complexity", "analyzer_availability",
                "staff_on_duty", "promised_turnaround", "recent_downtime", "urgent_batch",
                "queue_pressure_per_staff", "effective_capacity"
            ]
            cols_to_keep = [c for c in base_plus_cols if c in X_out.columns]
            return X_out[cols_to_keep]
        else:
            return X_out


def build_preprocessing_pipeline(feature_set="full_engineered"):
    engineer = LabFeatureEngineer(feature_set=feature_set)
    
    if feature_set == "base_only":
        continuous_features = [
            "pending_samples", "test_complexity", "analyzer_availability",
            "staff_on_duty", "promised_turnaround", "recent_downtime"
        ]
    elif feature_set == "base_plus_capacity":
        continuous_features = [
            "pending_samples", "test_complexity", "analyzer_availability",
            "staff_on_duty", "promised_turnaround", "recent_downtime",
            "queue_pressure_per_staff", "effective_capacity"
        ]
    else:
        continuous_features = [
            "pending_samples", "test_complexity", "analyzer_availability",
            "staff_on_duty", "promised_turnaround", "recent_downtime",
            "queue_pressure_per_staff", "effective_capacity",
            "effective_turnaround_budget", "complexity_queue_load"
        ]
        
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), continuous_features),
            ("passthrough", "passthrough", ["urgent_batch"])
        ],
        remainder="drop"
    )
    
    pipeline = Pipeline(steps=[
        ("feature_engineering", engineer),
        ("preprocessor", preprocessor)
    ])
    
    return pipeline


def materialize_feature_store():
    os.makedirs("feature_store", exist_ok=True)
    
    v1_path = "data/splits/v1_train.csv"
    v2_path = "data/splits/v2_train.csv"
    
    engineer = LabFeatureEngineer(feature_set="full_engineered")
    
    feature_store_metadata = {
        "timestamp": datetime.utcnow().isoformat(),
        "feature_sets": ["base_only", "base_plus_capacity", "full_engineered"],
        "tables": {}
    }
    
    for v_name, v_path in [("v1", v1_path), ("v2", v2_path)]:
        if os.path.exists(v_path):
            df = pd.read_csv(v_path)
            df_engineered = engineer.transform(df)
            out_path = f"feature_store/features_{v_name}.csv"
            df_engineered.to_csv(out_path, index=False)
            feature_store_metadata["tables"][f"features_{v_name}"] = {
                "path": out_path,
                "row_count": len(df_engineered),
                "columns": list(df_engineered.columns),
                "schema": {col: str(dtype) for col, dtype in df_engineered.dtypes.items()}
            }
            
    registry_path = "feature_store/feature_registry.json"
    with open(registry_path, "w") as f:
        json.dump(feature_store_metadata, f, indent=2)
        
    print("Feature store materialized successfully.")
