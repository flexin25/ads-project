"""Data loading, cleaning, feature engineering, and leak-free preprocessing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_SOURCE_CSV = DATA_DIR / "yield_df.csv"
RAW_DATA_CSV = DATA_DIR / "raw_data.csv"
CLEANED_DATA_CSV = DATA_DIR / "cleaned_data.csv"
CLEANING_LOG_JSON = DATA_DIR / "cleaning_log.json"

TARGET_COL = "hg/ha_yield"
CATEGORICAL_COLS = ["Area", "Item"]
BASE_NUMERIC_COLS = [
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]
ENGINEERED_NUMERIC_COLS = [
    "log_pesticides",
    "temp_rain_interaction",
]
NUMERIC_COLS = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS


def ensure_raw_data() -> Path:
    """Ensure data/raw_data.csv exists as a canonical copy of yield_df.csv."""
    if not RAW_DATA_CSV.exists():
        if not RAW_SOURCE_CSV.exists():
            raise FileNotFoundError(f"Expected raw dataset at {RAW_SOURCE_CSV}")
        shutil.copy2(RAW_SOURCE_CSV, RAW_DATA_CSV)
    return RAW_DATA_CSV


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """Load the raw crop yield dataset."""
    csv_path = path or ensure_raw_data()
    return pd.read_csv(csv_path)


def detect_iqr_outliers(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float | int]]:
    """Compute IQR bounds and outlier counts for numeric columns."""
    summary: dict[str, dict[str, float | int]] = {}
    for col in columns:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        summary[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outlier_count": count,
        }
    return summary


def clean_data(df: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean raw data: drop index column, strip text, remove exact duplicates, validate types."""
    cleaning_log: dict = {
        "raw_rows": int(len(df)),
        "raw_cols": int(df.shape[1]),
        "missing_values_before": {k: int(v) for k, v in df.isnull().sum().items() if v > 0},
    }

    cleaned = df.copy()
    if "Unnamed: 0" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Unnamed: 0"])
        cleaning_log["dropped_columns"] = ["Unnamed: 0"]

    for col in CATEGORICAL_COLS:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    for col in [TARGET_COL] + BASE_NUMERIC_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaning_log["duplicates_removed"] = int(before_dedup - len(cleaned))

    # Drop any rows missing the target
    before_target_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    cleaning_log["rows_dropped_missing_target"] = int(before_target_drop - len(cleaned))

    # Retain domain-valid outliers (e.g., high-yield tubers vs cereals, large-country pesticide totals)
    outlier_summary = detect_iqr_outliers(cleaned, [TARGET_COL] + BASE_NUMERIC_COLS)
    cleaning_log["iqr_outliers_detected_and_retained"] = outlier_summary
    cleaning_log["outlier_decision"] = (
        "Retained all IQR-flagged points because they represent genuine domain variance "
        "(e.g., root/tuber crops such as Potatoes and Cassava yield much higher hg/ha than cereals, "
        "and large agricultural producers use higher total pesticide tonnes)."
    )
    cleaning_log["cleaned_rows"] = int(len(cleaned))
    cleaning_log["cleaned_cols"] = int(cleaned.shape[1])

    if save:
        CLEANED_DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(CLEANED_DATA_CSV, index=False)
        with open(CLEANING_LOG_JSON, "w", encoding="utf-8") as f:
            json.dump(cleaning_log, f, indent=2)

    return cleaned, cleaning_log


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic domain features without target leakage."""
    out = df.copy()
    out["log_pesticides"] = np.log1p(out["pesticides_tonnes"].clip(lower=0))
    out["temp_rain_interaction"] = out["avg_temp"] * out["average_rain_fall_mm_per_year"]
    return out


def split_data(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split dataset into 70% train, 15% validation, and 15% test stratified by crop Item."""
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    featured = add_engineered_features(df)
    X = featured[FEATURE_COLS]
    y = featured[TARGET_COL]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(val_size + test_size),
        random_state=random_state,
        stratify=featured["Item"],
    )

    relative_test_size = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=random_state,
        stratify=X_temp["Item"],
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor() -> ColumnTransformer:
    """Build leak-free sklearn ColumnTransformer (fit on training data only)."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


if __name__ == "__main__":
    raw_df = load_raw_data()
    cleaned_df, log = clean_data(raw_df, save=True)
    print(f"Raw shape: {raw_df.shape} -> Cleaned shape: {cleaned_df.shape}")
    print(f"Duplicates removed: {log['duplicates_removed']}")
