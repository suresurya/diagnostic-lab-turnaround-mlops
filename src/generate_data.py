"""Synthetic laboratory samples for normal operation (V1) and a seasonal surge (V2).

Normalized draws use a NumPy Generator (PCG64). Integer counts are rounded with
numpy.rint, then normalized fields are recomputed from the physical values.
The label rule lives only in this module. It is not a model feature.
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ID_COLUMN,
    MANIFEST_PATH,
    RAW_EXPORT_COLUMNS,
    RAW_V1_PATH,
    RAW_V2_PATH,
    SPLIT_COLUMN,
    SPLIT_DIR,
    SPLIT_SEED,
    TARGET_COLUMN,
    V1_ROWS,
    V1_SEED,
    V2_ROWS,
    V2_SEED,
    VERSION_COLUMN,
    VERSIONS,
    ensure_dirs,
)
from src.features import normalized_frame
from src.utils import write_json

DRAW_ORDER = ("a", "b", "c", "d", "e", "f", "g")
LABEL_THRESHOLD = 0.53
NOISE_STD = 0.09

UNIFORM_BOUNDS = {
    "v1": {
        "a": (0.0, 1.0),
        "b": (0.0, 1.0),
        "c": (0.0, 1.0),
        "d": (0.0, 1.0),
        "e": (0.0, 1.0),
        "f": (0.0, 1.0),
        "g": (0.0, 1.0),
    },
    "v2": {
        "a": (0.25, 1.0),
        "b": (0.0, 1.0),
        "c": (0.0, 0.75),
        "d": (0.0, 0.75),
        "e": (0.0, 1.0),
        "f": (0.0, 1.0),
        "g": (0.25, 1.0),
    },
}


def risk_score(norms: pd.DataFrame) -> np.ndarray:
    """Label-generating score. Do not feed this function into the model."""
    a = norms["pending_norm"].to_numpy(dtype=float)
    b = norms["complexity_norm"].to_numpy(dtype=float)
    c = norms["availability_norm"].to_numpy(dtype=float)
    d = norms["staff_norm"].to_numpy(dtype=float)
    e = norms["reagent_norm"].to_numpy(dtype=float)
    f = norms["turnaround_norm"].to_numpy(dtype=float)
    g = norms["downtime_norm"].to_numpy(dtype=float)
    h = norms["urgent_batch"].to_numpy(dtype=float)
    return (
        0.18 * a
        + 0.14 * b
        + 0.13 * (1.0 - c)
        + 0.10 * (1.0 - d)
        + 0.07 * (1.0 - e)
        + 0.15 * (1.0 - f)
        + 0.09 * g
        + 0.05 * h
        + 0.15 * a * (1.0 - c)
    )


def _draw(n_rows: int, seed: int, version: str):
    bounds = UNIFORM_BOUNDS[version]
    rng = np.random.default_rng(seed)
    draws = {}
    for key in DRAW_ORDER:
        low, high = bounds[key]
        draws[key] = rng.uniform(low, high, n_rows)
    draws["h"] = rng.binomial(1, 0.5, n_rows).astype(float)
    noise = rng.normal(0.0, NOISE_STD, n_rows)
    return draws, noise


def _physical_frame(draws, version: str) -> pd.DataFrame:
    pending = np.clip(np.rint(draws["a"] * 180.0), 0, 180).astype(int)
    complexity = 1.0 + draws["b"] * 9.0
    availability = 40.0 + draws["c"] * 60.0
    staff = np.clip(np.rint(2.0 + draws["d"] * 10.0), 2, 12).astype(int)
    reagent = 10.0 + draws["e"] * 90.0
    turnaround = 30.0 + draws["f"] * 210.0
    downtime = draws["g"] * 90.0
    urgent = draws["h"].astype(int)
    prefix = version.upper()
    return pd.DataFrame(
        {
            ID_COLUMN: [f"{prefix}-{index + 1:04d}" for index in range(len(pending))],
            "pending_samples": pending,
            "test_complexity": complexity,
            "analyzer_availability": availability,
            "staff_on_duty": staff,
            "reagent_stock": reagent,
            "promised_turnaround": turnaround,
            "recent_downtime": downtime,
            "urgent_batch": urgent,
        }
    )


def generate_version(n_rows: int, seed: int, version: str) -> pd.DataFrame:
    draws, noise = _draw(n_rows, seed, version)
    frame = _physical_frame(draws, version)
    norms = normalized_frame(frame)
    if not np.allclose(norms["complexity_norm"].to_numpy(), draws["b"]):
        raise RuntimeError("continuous complexity normalization did not round-trip")
    labels = (risk_score(norms) + noise >= LABEL_THRESHOLD).astype(int)
    frame[TARGET_COLUMN] = labels
    return frame.loc[:, RAW_EXPORT_COLUMNS].copy()


def _split_version(frame: pd.DataFrame, version: str):
    train, holdout = train_test_split(
        frame,
        test_size=0.40,
        random_state=SPLIT_SEED,
        stratify=frame[TARGET_COLUMN],
    )
    validation, test = train_test_split(
        holdout,
        test_size=0.50,
        random_state=SPLIT_SEED,
        stratify=holdout[TARGET_COLUMN],
    )
    parts = {}
    for name, part in (("train", train), ("val", validation), ("test", test)):
        ordered = part.sort_values(ID_COLUMN).reset_index(drop=True)
        ordered[VERSION_COLUMN] = version
        ordered[SPLIT_COLUMN] = name
        parts[name] = ordered
    total = len(frame)
    if (len(parts["train"]), len(parts["val"]), len(parts["test"])) != (
        int(total * 0.60),
        int(total * 0.20),
        int(total * 0.20),
    ):
        raise RuntimeError(f"Unexpected split sizes for {version}")
    return parts


def _write_frame(frame: pd.DataFrame, path) -> None:
    frame.to_csv(path, index=False, float_format="%.12f")


def _sha256(path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def generate_and_save() -> dict:
    ensure_dirs()
    specs = {
        "v1": (V1_ROWS, V1_SEED, RAW_V1_PATH),
        "v2": (V2_ROWS, V2_SEED, RAW_V2_PATH),
    }
    raw_frames = {}
    split_frames = {split: [] for split in ("train", "val", "test")}
    manifest = {"generator": "numpy.random.default_rng", "split_seed": SPLIT_SEED, "versions": {}}

    for version in VERSIONS:
        n_rows, seed, path = specs[version]
        frame = generate_version(n_rows, seed, version)
        _write_frame(frame, path)
        raw_frames[version] = frame
        parts = _split_version(frame, version)
        for split, part in parts.items():
            _write_frame(part, SPLIT_DIR / f"{version}_{split}.csv")
            split_frames[split].append(part)
        manifest["versions"][version] = {
            "rows": int(n_rows),
            "seed": int(seed),
            "sha256": _sha256(path),
            "positive_labels": int(frame[TARGET_COLUMN].sum()),
            "positive_rate": float(frame[TARGET_COLUMN].mean()),
            "splits": {name: int(len(part)) for name, part in parts.items()},
        }

    for split, frames in split_frames.items():
        pooled = pd.concat(frames, ignore_index=True)
        _write_frame(pooled, SPLIT_DIR / f"pooled_{split}.csv")

    manifest["label_rule"] = "deadline_missed = 1 when risk_score + N(0, 0.09^2) >= 0.53"
    manifest["v2_condition"] = (
        "Seasonal surge: pending load U(0.25, 1), analyzer availability U(0, 0.75), "
        "staff U(0, 0.75), recent downtime U(0.25, 1). Other normalized inputs stay U(0, 1); "
        "urgent_batch stays Bernoulli(0.5)."
    )
    write_json(MANIFEST_PATH, manifest)
    print(
        "Generated V1 n={v1} positive_rate={p1:.3f}; V2 n={v2} positive_rate={p2:.3f}".format(
            v1=V1_ROWS,
            p1=manifest["versions"]["v1"]["positive_rate"],
            v2=V2_ROWS,
            p2=manifest["versions"]["v2"]["positive_rate"],
        )
    )
    return manifest


if __name__ == "__main__":
    generate_and_save()
