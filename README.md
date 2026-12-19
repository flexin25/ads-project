# Crop Yield Prediction — Advanced Data Science / Machine Learning Project

An end-to-end, reproducible machine learning pipeline and web application built according to the **Project Development Guide** using the Kaggle **Crop Yield Prediction Dataset** (FAO & World Bank climate/pesticide records, 1990–2013, 101 countries, 10 major crops).

## Project Structure

```text
ads project/
├── data/
│   ├── raw_data.csv              # Canonical raw dataset (28,242 rows x 8 cols)
│   ├── cleaned_data.csv          # Deduplicated & validated dataset (25,932 rows x 7 cols)
│   ├── cleaning_log.json         # Automated log of cleaning decisions & IQR outliers
│   └── ...                       # Original Kaggle source CSVs
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
├── models/
│   ├── trained_model.pkl         # Serialized sklearn Pipeline (preprocessor + tuned RF)
│   └── metadata.json             # Split sizes, valid categories, and evaluation metrics
├── src/
│   ├── preprocessing.py          # Cleaning, feature engineering, 70/15/15 split, ColumnTransformer
│   ├── eda.py                    # Generates 6 core EDA figures
│   ├── train.py                  # Baseline + candidate comparison, RandomizedSearchCV, test eval
│   └── predict.py                # Inference helper for single/batch predictions
├── reports/
│   ├── figures/                  # 9 publication-quality EDA and evaluation charts
│   ├── Project_Report.pdf        # 12-chapter academic project report
│   └── Presentation.pptx         # Project presentation slide deck
├── app.py                        # Flask web application & interactive prediction dashboard
├── requirements.txt
└── README.md
```

## Key Results (Untouched Test Set, 15% = 3,890 rows)

| Model | Train R² | Validation R² | Validation RMSE (hg/ha) |
|---|---:|---:|---:|
| Linear Regression (Baseline) | 0.7488 | 0.7551 | 41,654.25 |
| Decision Tree | 1.0000 | 0.9753 | 13,227.67 |
| SVR (RBF) | 0.6340 | 0.6304 | 51,173.19 |
| Random Forest | 0.9977 | 0.9834 | 10,860.34 |

**Final Tuned Random Forest Regressor** (`n_estimators=200`, `max_depth=20`, `max_features=1.0`):
- **Test R²:** `0.9861`
- **Test RMSE:** `10,079.67 hg/ha`
- **Test MAE:** `4,475.52 hg/ha`

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Reproduce preprocessing, EDA, and model training:**
   ```bash
   python -m src.preprocessing
   python -m src.eda
   python -m src.train
   ```
3. **Launch the web dashboard:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
