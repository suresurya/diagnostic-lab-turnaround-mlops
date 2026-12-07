"""Load versioned splits. Record identifiers are kept beside the modelling frame."""

import pandas as pd

from src.config import SPLIT_DIR, VERSIONS


def split_path(version: str, split: str):
    return SPLIT_DIR / f"{version}_{split}.csv"


def load_split(version: str, split: str) -> pd.DataFrame:
    path = split_path(version, split)
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    return pd.read_csv(path)


def load_pooled(split: str) -> pd.DataFrame:
    frames = [load_split(version, split) for version in VERSIONS]
    return pd.concat(frames, ignore_index=True)
