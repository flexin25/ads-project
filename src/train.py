"""Model training, validation comparison, hyperparameter tuning, and test evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import (
    CLEANED_DATA_CSV,
    TARGET_COL,
    build_preprocessor,
    clean_data,
    load_raw_data,
    split_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TRAINED_MODEL_PATH = MODELS_DIR / "trained_model.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics: MAE, MSE, RMSE, R-squared."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def save_evaluation_figures(
    comparison_df: pd.DataFrame,
    y_test: pd.Series,
    y_test_pred: np.ndarray,
    best_pipeline: Pipeline,
) -> None:
    """Save model comparison, actual-vs-predicted, and feature importance charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 7. Training vs Validation R2 & RMSE comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(comparison_df))
    w = 0.36

    axes[0].bar(x - w / 2, comparison_df["train_r2"], width=w, label="Train R²", color="#2b6cb0")
    axes[0].bar(x + w / 2, comparison_df["val_r2"], width=w, label="Validation R²", color="#0d7377")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comparison_df["model"], rotation=15, ha="right")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Training vs Validation R² (Overfitting Check)", fontweight="bold")
    axes[0].set_ylabel("R² Score")
    axes[0].legend()

    axes[1].bar(x - w / 2, comparison_df["train_rmse"], width=w, label="Train RMSE", color="#2b6cb0")
    axes[1].bar(x + w / 2, comparison_df["val_rmse"], width=w, label="Validation RMSE", color="#0d7377")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(comparison_df["model"], rotation=15, ha="right")
    axes[1].set_title("Training vs Validation RMSE (hg/ha)", fontweight="bold")
    axes[1].set_ylabel("RMSE (hg/ha)")
    axes[1].legend()

    fig.suptitle("07 | Candidate Model Comparison (Baseline vs Tree Ensembles & SVR)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_model_comparison_train_vs_val.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 8. Untouched Test Set: Actual vs Predicted + Residuals
    residuals = y_test.values - y_test_pred
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    axes[0].scatter(y_test, y_test_pred, alpha=0.35, s=16, color="#0d7377")
    lims = [0, max(float(y_test.max()), float(y_test_pred.max())) * 1.02]
    axes[0].plot(lims, lims, "r--", lw=1.5, label="Ideal y = x")
    axes[0].set_title("Actual vs Predicted Yield (Test Set)", fontweight="bold")
    axes[0].set_xlabel("Actual Yield (hg/ha)")
    axes[0].set_ylabel("Predicted Yield (hg/ha)")
    axes[0].legend()

    sns.histplot(residuals, bins=45, kde=True, color="#0d7377", ax=axes[1])
    axes[1].axvline(0, color="red", linestyle="--", lw=1.2)
    axes[1].set_title("Test Residual Distribution (Actual - Predicted)", fontweight="bold")
    axes[1].set_xlabel("Residual (hg/ha)")
    axes[1].set_ylabel("Count")

    fig.suptitle("08 | Final Tuned Random Forest Evaluation on Untouched Test Set", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_final_test_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 9. Feature Importance (Top 15)
    pre = best_pipeline.named_steps["preprocessor"]
    reg = best_pipeline.named_steps["regressor"]
    feature_names = pre.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    imp = pd.Series(reg.feature_importances_, index=clean_names).sort_values(ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sns.barplot(x=imp.values, y=imp.index, color="#0d7377", ax=ax)
    ax.set_title("09 | Top 15 Feature Importances (Tuned Random Forest)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> dict:
    """Run full training, validation, hyperparameter tuning, and untouched test evaluation."""
    if CLEANED_DATA_CSV.exists():
        df = pd.read_csv(CLEANED_DATA_CSV)
    else:
        raw_df = load_raw_data()
        df, _ = clean_data(raw_df, save=True)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # Fit preprocessor ONLY on training data to prevent leakage
    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)

    candidates = {
        "Linear Regression (Baseline)": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "SVR (RBF)": SVR(kernel="rbf", C=1000.0, gamma="scale"),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    }

    rows = []
    for name, est in candidates.items():
        est.fit(X_train_proc, y_train)
        tr_metrics = compute_metrics(y_train, est.predict(X_train_proc))
        va_metrics = compute_metrics(y_val, est.predict(X_val_proc))
        rows.append(
            {
                "model": name,
                "train_mae": tr_metrics["mae"],
                "train_rmse": tr_metrics["rmse"],
                "train_r2": tr_metrics["r2"],
                "val_mae": va_metrics["mae"],
                "val_rmse": va_metrics["rmse"],
                "val_r2": va_metrics["r2"],
            }
        )
        print(f"{name:30s} | Train R2={tr_metrics['r2']:.4f} | Val R2={va_metrics['r2']:.4f} | Val RMSE={va_metrics['rmse']:.2f}")

    comparison_df = pd.DataFrame(rows)

    # Hyperparameter tuning for Random Forest using RandomizedSearchCV on training data
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", RandomForestRegressor(random_state=42, n_jobs=-1)),
        ]
    )
    param_distributions = {
        "regressor__n_estimators": [100, 150, 200],
        "regressor__max_depth": [None, 20, 30],
        "regressor__min_samples_split": [2, 5],
        "regressor__min_samples_leaf": [1, 2],
        "regressor__max_features": ["sqrt", 0.7, 1.0],
    }

    search = RandomizedSearchCV(
        rf_pipeline,
        param_distributions=param_distributions,
        n_iter=8,
        cv=3,
        scoring="r2",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_pipeline = search.best_estimator_

    # Evaluate final tuned model on Train, Validation, and untouched Test set
    final_train_metrics = compute_metrics(y_train, best_pipeline.predict(X_train))
    final_val_metrics = compute_metrics(y_val, best_pipeline.predict(X_val))
    y_test_pred = best_pipeline.predict(X_test)
    final_test_metrics = compute_metrics(y_test, y_test_pred)

    print("\n=== Final Tuned Random Forest ===")
    print("Best Params:", search.best_params_)
    print("Train:", final_train_metrics)
    print("Val:  ", final_val_metrics)
    print("Test: ", final_test_metrics)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, TRAINED_MODEL_PATH)

    save_evaluation_figures(comparison_df, y_test, y_test_pred, best_pipeline)

    metadata = {
        "dataset_rows": int(len(df)),
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "areas": sorted(df["Area"].unique().tolist()),
        "items": sorted(df["Item"].unique().tolist()),
        "numeric_ranges": {
            "Year": [int(df["Year"].min()), int(df["Year"].max())],
            "average_rain_fall_mm_per_year": [
                round(float(df["average_rain_fall_mm_per_year"].min()), 2),
                round(float(df["average_rain_fall_mm_per_year"].max()), 2),
                round(float(df["average_rain_fall_mm_per_year"].median()), 2),
            ],
            "pesticides_tonnes": [
                round(float(df["pesticides_tonnes"].min()), 2),
                round(float(df["pesticides_tonnes"].max()), 2),
                round(float(df["pesticides_tonnes"].median()), 2),
            ],
            "avg_temp": [
                round(float(df["avg_temp"].min()), 2),
                round(float(df["avg_temp"].max()), 2),
                round(float(df["avg_temp"].median()), 2),
            ],
        },
        "candidate_comparison": rows,
        "best_model": "Tuned Random Forest Regressor",
        "best_params": {k.replace("regressor__", ""): v for k, v in search.best_params_.items()},
        "final_metrics": {
            "train": final_train_metrics,
            "validation": final_val_metrics,
            "test": final_test_metrics,
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    train_and_evaluate()
