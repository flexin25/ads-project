"""Inference module for loading the trained pipeline and predicting crop yield."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.preprocessing import add_engineered_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
TRAINED_MODEL_PATH = MODELS_DIR / "trained_model.pkl"


def load_model(model_path: Path | None = None):
    """Load the serialized sklearn Pipeline from disk."""
    path = model_path or TRAINED_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found at {path}. Run src/train.py first.")
    return joblib.load(path)


def predict_yield(
    area: str,
    item: str,
    year: int,
    average_rain_fall_mm_per_year: float,
    pesticides_tonnes: float,
    avg_temp: float,
    model: Any = None,
) -> float:
    """Predict crop yield in hg/ha for a single observation."""
    pipeline = model or load_model()
    row = pd.DataFrame(
        [
            {
                "Area": area.strip(),
                "Item": item.strip(),
                "Year": int(year),
                "average_rain_fall_mm_per_year": float(average_rain_fall_mm_per_year),
                "pesticides_tonnes": float(pesticides_tonnes),
                "avg_temp": float(avg_temp),
            }
        ]
    )
    featured = add_engineered_features(row)
    pred = float(pipeline.predict(featured)[0])
    return max(0.0, round(pred, 2))


if __name__ == "__main__":
    val = predict_yield(
        area="India",
        item="Wheat",
        year=2013,
        average_rain_fall_mm_per_year=1083.0,
        pesticides_tonnes=45000.0,
        avg_temp=24.5,
    )
    print(f"Sample prediction (India, Wheat, 2013): {val:.2f} hg/ha ({val/10000:.2f} tonnes/ha)")
