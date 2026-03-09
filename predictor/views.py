from __future__ import annotations

from pathlib import Path
import base64
from io import BytesIO
import hashlib

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from django.conf import settings
from django.shortcuts import render
import plotly.graph_objects as go

from predictor.data_exploration import data_exploration, dataset_exploration


BASE_DIR = Path(settings.BASE_DIR)
DATASET_PATH = BASE_DIR / "dummy-data" / "vehicles_ml_dataset.csv"

REGRESSION_MODEL_PATH = BASE_DIR / "model_generators" / "regression" / "regression_model.pkl"
CLASSIFICATION_MODEL_PATH = (
    BASE_DIR / "model_generators" / "classification" / "classification_model.pkl"
)
CLUSTERING_MODEL_PATH = BASE_DIR / "model_generators" / "clustering" / "clustering_model.pkl"


def _load_or_train_regression_model():
    if REGRESSION_MODEL_PATH.exists():
        return joblib.load(REGRESSION_MODEL_PATH)

    from model_generators.regression.train_regression import train_and_save_regression_model

    return train_and_save_regression_model(
        dataset_path=DATASET_PATH,
        model_path=REGRESSION_MODEL_PATH,
    )


def _load_or_train_classification_model():
    if CLASSIFICATION_MODEL_PATH.exists():
        return joblib.load(CLASSIFICATION_MODEL_PATH)

    from model_generators.classification.train_classifier import (
        train_and_save_classification_model,
    )

    return train_and_save_classification_model(
        dataset_path=DATASET_PATH,
        model_path=CLASSIFICATION_MODEL_PATH,
    )


def _load_or_train_clustering_model():
    if CLUSTERING_MODEL_PATH.exists():
        return joblib.load(CLUSTERING_MODEL_PATH)

    from model_generators.clustering.train_cluster import train_and_save_clustering_model

    return train_and_save_clustering_model(
        dataset_path=DATASET_PATH,
        model_path=CLUSTERING_MODEL_PATH,
    )


def data_exploration_view(request):
    df = pd.read_csv(DATASET_PATH)

    matplotlib.use("Agg")
    district_plot_png = None
    district_plot_error = None
    try:
        counts = (
            df.groupby("district")
            .size()
            .reset_index(name="client_count")
            .sort_values("client_count", ascending=False)
        )

        top = counts.head(20)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(top["district"], top["client_count"], color="#0d6efd")
        ax.set_title("Top Districts by Number of Vehicle Clients")
        ax.set_xlabel("District")
        ax.set_ylabel("Client Count")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()

        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        buf.seek(0)

        district_plot_png = base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        district_plot_error = str(e)

    district_map_html = None
    district_map_error = None
    try:
        import json
        geojson_path = DATASET_PATH.parent / "rwanda_districts.geojson"
        with open(geojson_path, "r") as f:
            rwanda_geojson = json.load(f)

        district_counts = (
            df.groupby("district")
            .size()
            .reset_index(name="num_clients")
        )

        import plotly.express as px
        fig = px.choropleth_mapbox(
            district_counts,
            geojson=rwanda_geojson,
            locations="district",
            featureidkey="properties.shapeName",
            color="num_clients",
            color_continuous_scale="Viridis",
            mapbox_style="carto-positron",
            zoom=7.5,
            center={"lat": -1.94, "lon": 29.87},
            opacity=0.6,
            labels={"num_clients": "Vehicle Clients", "district": "District"},
            title="Vehicle Clients by Rwanda District (Actual Boundaries)"
        )
        fig.update_layout(margin={"r": 0, "t": 50, "l": 0, "b": 0})

        district_map_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    except Exception as e:
        district_map_error = str(e)

    context = {
        "data_exploration": data_exploration(df),
        "dataset_exploration": dataset_exploration(df),
        "district_plot_png": district_plot_png,
        "district_plot_error": district_plot_error,
        "district_map_html": district_map_html,
        "district_map_error": district_map_error,
    }
    return render(request, "predictor/index.html", context)


def regression_analysis(request):
    from model_generators.regression.train_regression import evaluate_regression_model

    regression_model = _load_or_train_regression_model()

    context = {"evaluations": evaluate_regression_model(dataset_path=DATASET_PATH)}
    if request.method == "POST":
        year = int(request.POST["year"])
        km = float(request.POST["km"])
        seats = int(request.POST["seats"])
        income = float(request.POST["income"])
        prediction = regression_model.predict([[year, km, seats, income]])[0]
        context["price"] = prediction

    return render(request, "predictor/regression_analysis.html", context)


def classification_analysis(request):
    from model_generators.classification.train_classifier import (
        evaluate_classification_model,
    )

    classification_model = _load_or_train_classification_model()

    context = {"evaluations": evaluate_classification_model(dataset_path=DATASET_PATH)}
    if request.method == "POST":
        year = int(request.POST["year"])
        km = float(request.POST["km"])
        seats = int(request.POST["seats"])
        income = float(request.POST["income"])
        prediction = classification_model.predict([[year, km, seats, income]])[0]
        context["prediction"] = prediction

    return render(request, "predictor/classification_analysis.html", context)


def clustering_analysis(request):
    from model_generators.clustering.train_cluster import evaluate_clustering_model

    regression_model = _load_or_train_regression_model()
    clustering_model = _load_or_train_clustering_model()

    context = {"evaluations": evaluate_clustering_model(dataset_path=DATASET_PATH)}

    if request.method == "POST":
        try:
            year = int(request.POST["year"])
            km = float(request.POST["km"])
            seats = int(request.POST["seats"])
            income = float(request.POST["income"])

            predicted_price = regression_model.predict([[year, km, seats, income]])[0]
            cluster_id = clustering_model.predict([[income, predicted_price]])[0]

            mapping = {
                0: "Economy",
                1: "Standard",
                2: "Premium",
            }
            context.update(
                {
                    "prediction": mapping.get(int(cluster_id), "Unknown"),
                    "price": predicted_price,
                }
            )
        except Exception as e:
            context["error"] = str(e)

    return render(request, "predictor/clustering_analysis.html", context)
