"""Score a CSV of laboratory samples with the frozen model.

The output columns are record_id and prediction. Predictions are 1 when the
sample is classed as missing its deadline and 0 otherwise.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ID_COLUMN, RAW_COLUMNS
from src.serving import load_frozen_model
from src.validation import InputError, validate_frame


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def score_file(input_path: str, output_path: str) -> pd.DataFrame:
    source = Path(input_path)
    if not source.exists():
        fail(f"Input file not found: {source}")
    frame = pd.read_csv(source)
    frame.columns = [str(column).strip() for column in frame.columns]
    if ID_COLUMN not in frame.columns:
        fail("Input CSV must contain record_id")
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        fail(f"Missing columns: {missing}")
    try:
        validate_frame(frame)
    except InputError as exc:
        fail(f"Invalid input: {exc}")
    predictions = load_frozen_model().predict(frame[RAW_COLUMNS])
    output = pd.DataFrame(
        {
            ID_COLUMN: frame[ID_COLUMN].to_numpy(),
            "prediction": np_as_int(predictions),
        }
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return output


def np_as_int(predictions):
    import numpy as np

    return np.asarray(predictions).astype(int)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Predict laboratory deadline misses.")
    parser.add_argument("--input", required=True, help="CSV path with record_id and sample features")
    parser.add_argument("--output", required=True, help="CSV path for record_id and prediction")
    args = parser.parse_args()
    scored = score_file(args.input, args.output)
    print(f"Wrote {len(scored)} predictions to {args.output}")


if __name__ == "__main__":
    main()
