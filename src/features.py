"""Stateless feature maps shared by the feature store, training, and inference.

The label equation, the latent noise, and the deadline target are not features.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import RAW_COLUMNS

BASE_FEATURES = [
    "pending_norm",
    "complexity_norm",
    "availability_norm",
    "staff_norm",
    "reagent_norm",
    "turnaround_norm",
    "downtime_norm",
    "urgent_batch",
]

DERIVED_FEATURES = [
    "samples_per_staff",
    "downtime_to_promise",
    "queue_when_analyzers_down",
    "complexity_per_minute",
    "staff_availability",
]

FEATURE_SETS = {
    "base": list(BASE_FEATURES),
    "ratios": BASE_FEATURES + ["samples_per_staff", "downtime_to_promise"],
    "queue": BASE_FEATURES + ["queue_when_analyzers_down", "samples_per_staff"],
    "full": BASE_FEATURES + DERIVED_FEATURES,
}

FEATURE_CATALOG = {
    "pending_norm": "Pending samples divided by the 180-sample operating range.",
    "complexity_norm": "Test complexity index mapped from [1, 10] onto [0, 1].",
    "availability_norm": "Analyzer availability mapped from [40, 100] percent onto [0, 1].",
    "staff_norm": "Staff on duty mapped from [2, 12] onto [0, 1].",
    "reagent_norm": "Reagent stock mapped from [10, 100] percent onto [0, 1].",
    "turnaround_norm": "Promised turnaround mapped from [30, 240] minutes onto [0, 1].",
    "downtime_norm": "Recent downtime divided by the 90-minute operating range.",
    "urgent_batch": "Urgent batch flag, unchanged from the source column.",
    "samples_per_staff": "Pending samples divided by staff on duty.",
    "downtime_to_promise": "Recent downtime divided by the promised turnaround.",
    "queue_when_analyzers_down": "Normalized queue multiplied by analyzer unavailability.",
    "complexity_per_minute": "Test complexity index divided by the promised turnaround.",
    "staff_availability": "Product of normalized staffing and normalized analyzer availability.",
}


def normalized_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Map physical laboratory fields back onto the unit interval."""
    pending = df["pending_samples"].to_numpy(dtype=float)
    complexity = df["test_complexity"].to_numpy(dtype=float)
    availability = df["analyzer_availability"].to_numpy(dtype=float)
    staff = df["staff_on_duty"].to_numpy(dtype=float)
    reagent = df["reagent_stock"].to_numpy(dtype=float)
    turnaround = df["promised_turnaround"].to_numpy(dtype=float)
    downtime = df["recent_downtime"].to_numpy(dtype=float)
    urgent = df["urgent_batch"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "pending_norm": pending / 180.0,
            "complexity_norm": (complexity - 1.0) / 9.0,
            "availability_norm": (availability - 40.0) / 60.0,
            "staff_norm": (staff - 2.0) / 10.0,
            "reagent_norm": (reagent - 10.0) / 90.0,
            "turnaround_norm": (turnaround - 30.0) / 210.0,
            "downtime_norm": downtime / 90.0,
            "urgent_batch": urgent,
        }
    )


def as_raw_frame(values) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        missing = [column for column in RAW_COLUMNS if column not in values.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        frame = values.loc[:, RAW_COLUMNS].copy()
    else:
        array = np.asarray(values, dtype=float)
        if array.ndim != 2 or array.shape[1] != len(RAW_COLUMNS):
            raise ValueError(
                f"Expected {len(RAW_COLUMNS)} columns in order {RAW_COLUMNS}, got shape {getattr(array, 'shape', None)}"
            )
        frame = pd.DataFrame(array, columns=RAW_COLUMNS)
    return frame.reset_index(drop=True)


def build_all_features(values) -> pd.DataFrame:
    """Build every stored feature. Column subsets are applied by the transformer."""
    raw = as_raw_frame(values)
    features = normalized_frame(raw)
    pending = raw["pending_samples"].to_numpy(dtype=float)
    staff = np.maximum(raw["staff_on_duty"].to_numpy(dtype=float), 1.0)
    turnaround = np.maximum(raw["promised_turnaround"].to_numpy(dtype=float), 1.0)
    complexity = raw["test_complexity"].to_numpy(dtype=float)
    downtime = raw["recent_downtime"].to_numpy(dtype=float)
    features["samples_per_staff"] = pending / staff
    features["downtime_to_promise"] = downtime / turnaround
    features["queue_when_analyzers_down"] = features["pending_norm"].to_numpy() * (
        1.0 - features["availability_norm"].to_numpy()
    )
    features["complexity_per_minute"] = complexity / turnaround
    features["staff_availability"] = features["staff_norm"].to_numpy() * features["availability_norm"].to_numpy()
    return features


def derived_count(feature_set: str) -> int:
    return sum(column in DERIVED_FEATURES for column in FEATURE_SETS[feature_set])


class LabFeatureBuilder(TransformerMixin, BaseEstimator):
    """Select a named feature set. Fit stores the column list and learns no statistics."""

    def __init__(self, feature_set: str = "full"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        self.feature_names_ = list(FEATURE_SETS[self.feature_set])
        self.n_features_in_ = len(RAW_COLUMNS)
        return self

    def transform(self, X):
        if not hasattr(self, "feature_names_"):
            self.fit(X)
        features = build_all_features(X)
        return features.loc[:, self.feature_names_].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        names = getattr(self, "feature_names_", FEATURE_SETS[self.feature_set])
        return np.asarray(names, dtype=object)
