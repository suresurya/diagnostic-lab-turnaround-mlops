"""Input checks shared by the API, the batch scorer, and CI tests."""

import math

import pandas as pd

from src.config import RAW_COLUMNS


class InputError(ValueError):
    """Raised when a sample violates a serving constraint."""


def _as_float(record, column: str) -> float:
    if column not in record or record[column] is None:
        raise InputError(f"{column} is required")
    try:
        value = float(record[column])
    except (TypeError, ValueError) as exc:
        raise InputError(f"{column} must be a finite number") from exc
    if not math.isfinite(value):
        raise InputError(f"{column} must be a finite number")
    return value


def validate_record(record) -> None:
    """Reject a negative sample count or analyzer availability above 100 percent."""
    if not isinstance(record, dict):
        record = dict(record)
    pending = _as_float(record, "pending_samples")
    availability = _as_float(record, "analyzer_availability")
    if pending < 0:
        raise InputError("pending_samples cannot be negative")
    if availability > 100:
        raise InputError("analyzer_availability cannot exceed 100")
    urgent = _as_float(record, "urgent_batch")
    if urgent not in (0.0, 1.0):
        raise InputError("urgent_batch must be 0 or 1")
    for column in RAW_COLUMNS:
        _as_float(record, column)


def validate_frame(frame: pd.DataFrame) -> None:
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise InputError(f"Missing columns: {missing}")
    errors = []
    for position, (_, row) in enumerate(frame.iterrows()):
        try:
            validate_record(row.to_dict())
        except InputError as exc:
            errors.append(f"row {position}: {exc}")
    if errors:
        preview = "; ".join(errors[:8])
        remainder = len(errors) - 8
        if remainder > 0:
            preview = f"{preview}; and {remainder} more"
        raise InputError(preview)
