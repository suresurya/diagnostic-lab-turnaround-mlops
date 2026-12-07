"""Feature engineering, feature store reuse, and train/inference parity tests."""

import numpy as np
import pandas as pd

from src.config import FEATURE_CATALOG_PATH, FEATURE_STORE_PATH, RAW_COLUMNS, TARGET_COLUMN
from src.data import load_split
from src.features import DERIVED_FEATURES, FEATURE_SETS, LabFeatureBuilder, build_all_features
from src.utils import read_json


def test_derived_features_exclude_target_and_noise():
    assert len(DERIVED_FEATURES) >= 2
    for name, columns in FEATURE_SETS.items():
        assert TARGET_COLUMN not in columns, f"Target leaked into {name}"
        assert "noise" not in columns
        assert "risk_score" not in columns


def test_feature_store_reuse_matches_inference_transformer():
    if not FEATURE_STORE_PATH.exists():
        from src.train import build_feature_store

        build_feature_store()

    store = pd.read_csv(FEATURE_STORE_PATH)
    catalog = read_json(FEATURE_CATALOG_PATH)
    assert len(store) == 1200
    assert set(DERIVED_FEATURES).issubset(store.columns)
    assert set(DERIVED_FEATURES).issubset(catalog["features"].keys())

    # Verify identical transformations between stored features and inference-time LabFeatureBuilder
    v1_test_raw = load_split("v1", "test")
    stored_slice = store[(store["dataset_version"] == "v1") & (store["split"] == "test")].reset_index(drop=True)
    assert (stored_slice["record_id"] == v1_test_raw["record_id"]).all()

    builder = LabFeatureBuilder(feature_set="full").fit(v1_test_raw[RAW_COLUMNS])
    transformed = builder.transform(v1_test_raw[RAW_COLUMNS])
    expected = stored_slice[FEATURE_SETS["full"]].to_numpy(dtype=float)
    assert np.allclose(transformed, expected, atol=1e-10)

    # Also verify single-row inference matches full batch build_all_features
    single_row = v1_test_raw[RAW_COLUMNS].iloc[[0]]
    single_out = builder.transform(single_row)
    assert np.allclose(single_out[0], expected[0], atol=1e-10)
    assert np.allclose(
        build_all_features(single_row)[FEATURE_SETS["full"]].to_numpy(dtype=float)[0],
        expected[0],
        atol=1e-10,
    )
