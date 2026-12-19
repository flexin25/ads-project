"""Exploratory Data Analysis script generating the 6 core visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import CLEANED_DATA_CSV, TARGET_COL

FIGURES_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"


def generate_eda_figures(df: pd.DataFrame | None = None) -> list[Path]:
    """Generate and save all 6 EDA charts with meaningful titles and clean styling."""
    if df is None:
        df = pd.read_csv(CLEANED_DATA_CSV)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="crest")
    saved: list[Path] = []

    # 1. Histogram: Yield distribution (raw & log1p)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(df[TARGET_COL], bins=45, kde=True, color="#0d7377", ax=axes[0])
    axes[0].set_title("Crop Yield Distribution (hg/ha)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Yield (hg/ha)")
    axes[0].set_ylabel("Count")

    sns.histplot(np.log1p(df[TARGET_COL]), bins=40, kde=True, color="#14a098", ax=axes[1])
    axes[1].set_title("Log-Transformed Yield Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("log(1 + Yield)")
    axes[1].set_ylabel("Count")
    fig.suptitle("01 | Target Variable Distribution (Right-Skewed Raw vs Normal-Like Log)", fontweight="bold")
    fig.tight_layout()
    p1 = FIGURES_DIR / "01_yield_distribution_histogram.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Box plot: Yield by Crop Item
    order = df.groupby("Item")[TARGET_COL].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.boxplot(data=df, x="Item", y=TARGET_COL, order=order, color="#0d7377", ax=ax)
    ax.set_title("02 | Crop Yield Quartiles & Outliers by Crop Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Crop (Item)")
    ax.set_ylabel("Yield (hg/ha)")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    p2 = FIGURES_DIR / "02_yield_by_crop_boxplot.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Scatter plots: Climate & Pesticide relationships vs Yield
    sample = df.sample(n=min(4000, len(df)), random_state=42)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    pairs = [
        ("average_rain_fall_mm_per_year", "Average Rainfall (mm/year)"),
        ("avg_temp", "Average Temperature (°C)"),
        ("pesticides_tonnes", "Pesticides (tonnes)"),
    ]
    for ax, (col, label) in zip(axes, pairs):
        sns.scatterplot(data=sample, x=col, y=TARGET_COL, alpha=0.35, s=18, color="#0d7377", ax=ax)
        ax.set_title(f"Yield vs {label}", fontsize=11, fontweight="bold")
        ax.set_xlabel(label)
        ax.set_ylabel("Yield (hg/ha)")
    fig.suptitle("03 | Feature Relationships with Crop Yield (Sampled n=4,000)", fontweight="bold")
    fig.tight_layout()
    p3 = FIGURES_DIR / "03_feature_relationships_scatter.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Correlation Heatmap
    num_cols = ["Year", "hg/ha_yield", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=0.5, ax=ax)
    ax.set_title("04 | Pearson Correlation Matrix of Numerical Features", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p4 = FIGURES_DIR / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Line chart: Time trends (1990-2013) for top 5 crops by record count
    top_crops = df["Item"].value_counts().head(5).index.tolist()
    trend = df[df["Item"].isin(top_crops)].groupby(["Year", "Item"])[TARGET_COL].mean().reset_index()
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.lineplot(data=trend, x="Year", y=TARGET_COL, hue="Item", marker="o", linewidth=2, ax=ax)
    ax.set_title("05 | Global Average Yield Trends Over Time (1990–2013)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean Yield (hg/ha)")
    ax.legend(title="Crop", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    p5 = FIGURES_DIR / "05_yield_time_trends_line.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # 6. Bar chart: Top 10 Countries by Mean Yield
    top_areas = df.groupby("Area")[TARGET_COL].mean().sort_values(ascending=False).head(10).reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=top_areas, x=TARGET_COL, y="Area", color="#0d7377", ax=ax)
    ax.set_title("06 | Top 10 Countries by Mean Crop Yield (hg/ha)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean Yield (hg/ha)")
    ax.set_ylabel("Country (Area)")
    fig.tight_layout()
    p6 = FIGURES_DIR / "06_top_countries_bar.png"
    fig.savefig(p6, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    return saved


if __name__ == "__main__":
    paths = generate_eda_figures()
    print(f"Generated {len(paths)} EDA figures in {FIGURES_DIR}")
