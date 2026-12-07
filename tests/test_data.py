"""Dataset contract: sizes, ranges, seeds, label equation, and the V2 shift."""

import numpy as np
import pandas as pd

from src.config import RAW_EXPORT_COLUMNS, RAW_V1_PATH, RAW_V2_PATH, SPLIT_DIR, TARGET_COLUMN, V1_ROWS, V2_ROWS
from src.generate_data import generate_and_save, generate_version, risk_score


def test_risk_score_matches_the_specified_formula():
    saturated = pd.DataFrame(
        [
            {
                "pending_norm": 1.0,
                "complexity_norm": 1.0,
                "availability_norm": 0.0,
                "staff_norm": 0.0,
                "reagent_norm": 0.0,
                "turnaround_norm": 0.0,
                "downtime_norm": 1.0,
                "urgent_batch": 1.0,
            }
        ]
    )
    quiet = pd.DataFrame(
        [
            {
                "pending_norm": 0.0,
                "complexity_norm": 0.0,
                "availability_norm": 1.0,
                "staff_norm": 1.0,
                "reagent_norm": 1.0,
                "turnaround_norm": 1.0,
                "downtime_norm": 0.0,
                "urgent_batch": 0.0,
            }
        ]
    )
    assert risk_score(saturated)[0] == np.float64(1.06) or abs(risk_score(saturated)[0] - 1.06) < 1e-12
    assert abs(risk_score(quiet)[0]) < 1e-12


def test_versions_ranges_shift_and_splits():
    first = generate_version(V1_ROWS, 42, "v1")
    second = generate_version(V1_ROWS, 42, "v1")
    pd.testing.assert_frame_equal(first, second)
    generate_and_save()

    v1 = pd.read_csv(RAW_V1_PATH)
    v2 = pd.read_csv(RAW_V2_PATH)
    assert list(v1.columns) == RAW_EXPORT_COLUMNS
    assert list(v2.columns) == RAW_EXPORT_COLUMNS
    assert len(v1) == 800
    assert len(v2) == 400
    assert v1["record_id"].is_unique
    assert v2["record_id"].is_unique
    for frame in (v1, v2):
        assert frame["pending_samples"].between(0, 180).all()
        assert frame["test_complexity"].between(1, 10).all()
        assert frame["analyzer_availability"].between(40, 100).all()
        assert frame["staff_on_duty"].between(2, 12).all()
        assert frame["reagent_stock"].between(10, 100).all()
        assert frame["promised_turnaround"].between(30, 240).all()
        assert frame["recent_downtime"].between(0, 90).all()
        assert set(frame["urgent_batch"].unique()).issubset({0, 1})
        assert set(frame[TARGET_COLUMN].unique()).issubset({0, 1})
        assert frame["pending_samples"].dtype.kind in "iu"
        assert frame["staff_on_duty"].dtype.kind in "iu"

    assert v2["pending_samples"].mean() > v1["pending_samples"].mean()
    assert v2["analyzer_availability"].mean() < v1["analyzer_availability"].mean()
    assert v2["recent_downtime"].mean() > v1["recent_downtime"].mean()
    assert v2["staff_on_duty"].mean() < v1["staff_on_duty"].mean()

    assert len(pd.read_csv(SPLIT_DIR / "v1_train.csv")) == 480
    assert len(pd.read_csv(SPLIT_DIR / "v1_val.csv")) == 160
    assert len(pd.read_csv(SPLIT_DIR / "v1_test.csv")) == 160
    assert len(pd.read_csv(SPLIT_DIR / "v2_train.csv")) == 240
    assert len(pd.read_csv(SPLIT_DIR / "v2_val.csv")) == 80
    assert len(pd.read_csv(SPLIT_DIR / "v2_test.csv")) == 80
    assert len(pd.read_csv(SPLIT_DIR / "pooled_train.csv")) == 720
    assert len(pd.read_csv(SPLIT_DIR / "pooled_test.csv")) == 240

    disk = pd.read_csv(RAW_V1_PATH)
    assert (disk[TARGET_COLUMN].to_numpy() == first[TARGET_COLUMN].to_numpy()).all()
    assert np.allclose(disk["test_complexity"], first["test_complexity"], atol=1e-8)
