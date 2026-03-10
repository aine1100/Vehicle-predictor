from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from model_generators.data_cleaning import clean_dataset

FEATURES = ["year", "kilometers_driven", "seating_capacity", "estimated_income"]
TARGET = "selling_price"


def train_and_save_regression_model(
    dataset_path: str | Path,
    model_path: str | Path,
):
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)

    # --- Data Cleaning ---
    # Remove duplicates, nulls, and IQR outliers before training.
    # Price outliers especially distort regression — a $500k vehicle
    # in a dataset of $15k vehicles will dominate the error signal.
    df = clean_dataset(df, numeric_cols=FEATURES + [TARGET])

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, model_path)
    return model


def evaluate_regression_model(dataset_path: str | Path):
    dataset_path = Path(dataset_path)
    df = pd.read_csv(dataset_path)

    # --- Data Cleaning ---
    # Same cleaning as training so R² score reflects real performance
    # on clean data, not artificially dragged down by outlier predictions.
    df = clean_dataset(df, numeric_cols=FEATURES + [TARGET])

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    r2 = round(r2_score(y_test, predictions) * 100, 2)

    comparison_df = pd.DataFrame(
        {
            "Actual": y_test.values,
            "Predicted": predictions.round(2),
            "Difference": (y_test.values - predictions).round(2),
        }
    )

    return {
        "r2": r2,
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
    }