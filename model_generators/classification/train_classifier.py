from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from model_generators.data_cleaning import clean_dataset

FEATURES = ["year", "kilometers_driven", "seating_capacity", "estimated_income"]
TARGET = "income_level"


def train_and_save_classification_model(
    dataset_path: str | Path,
    model_path: str | Path,
):
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)

    # --- Data Cleaning ---
    # Remove duplicates, nulls, and IQR outliers before training.
    # Cleaner feature distributions improve RandomForest split quality.
    df = clean_dataset(df, numeric_cols=FEATURES)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, model_path)
    return model


def evaluate_classification_model(dataset_path: str | Path):
    dataset_path = Path(dataset_path)
    df = pd.read_csv(dataset_path)

    # --- Data Cleaning ---
    # Same cleaning as training to ensure evaluation is consistent.
    df = clean_dataset(df, numeric_cols=FEATURES)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = round(accuracy_score(y_test, predictions) * 100, 2)

    comparison_df = pd.DataFrame(
        {
            "Actual": y_test.values,
            "Predicted": predictions,
            "Match": y_test.values == predictions,
        }
    )

    return {
        "accuracy": accuracy,
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            justify="center",
            index=False,
        ),
    }