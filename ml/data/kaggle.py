"""Loader for the public ULB Kaggle credit-card fraud dataset (optional source).

Expects the standard `creditcard.csv` (columns Time, V1..V28, Amount, Class).
Features there are already PCA-anonymised, so training on this source uses the
V-columns directly and skips the Redis feature store.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
REQUIRED = ["Time", "Amount", "Class", *V_COLUMNS]


def load_kaggle_csv(path: str | Path) -> pd.DataFrame:
    """Load creditcard.csv, validate columns, and add a source marker.

    Returns a DataFrame with columns: Time, V1..V28, Amount, Class, source.
    """
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df = df[REQUIRED].copy()
    df["source"] = "kaggle"
    return df
