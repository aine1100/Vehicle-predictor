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

CLUSTERING_MODEL_BALANCED_PATH = BASE_DIR / "model_generators" / "clustering" / "clustering_model_balanced.pkl"
CLUSTERING_MODEL_OPTIMIZED_PATH = BASE_DIR / "model_generators" / "clustering" / "clustering_model_optimized.pkl"

REGRESSION_MODEL_PATH = BASE_DIR / "model_generators" / "regression" / "regression_model.pkl"
CLASSIFICATION_MODEL_PATH = BASE_DIR / "model_generators" / "classification" / "classification_model.pkl"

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


def _load_or_train_clustering_model(mode: str = "optimized"):
    path = CLUSTERING_MODEL_OPTIMIZED_PATH if mode == "optimized" else CLUSTERING_MODEL_BALANCED_PATH
    if path.exists():
        return joblib.load(path)

    from model_generators.clustering.train_cluster import train_and_save_clustering_model

    return train_and_save_clustering_model(
        dataset_path=DATASET_PATH,
        model_path=path,
        mode=mode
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
        import numpy as np
        geojson_path = DATASET_PATH.parent / "rwanda_districts.geojson"
        with open(geojson_path, "r") as f:
            rwanda_geojson = json.load(f)

        district_counts = (
            df.groupby("district")
            .size()
            .reset_index(name="num_clients")
        )

        # Calculate centroids for labels
        centroids = []
        for feature in rwanda_geojson["features"]:
            name = feature["properties"]["shapeName"]
            geom = feature["geometry"]
            if geom["type"] == "Polygon":
                coords = np.array(geom["coordinates"][0])
            elif geom["type"] == "MultiPolygon":
                # Use the first polygon's first ring for simplicity
                coords = np.array(geom["coordinates"][0][0])
            else:
                continue
            
            lat_c = np.mean(coords[:, 1])
            lon_c = np.mean(coords[:, 0])
            centroids.append({"district": name, "lat": lat_c, "lon": lon_c})
        
        centroid_df = pd.DataFrame(centroids)
        label_data = district_counts.merge(centroid_df, on="district")

        import plotly.express as px
        import plotly.graph_objects as go

        fig = px.choropleth_mapbox(
            district_counts,
            geojson=rwanda_geojson,
            locations="district",
            featureidkey="properties.shapeName",
            color="num_clients",
            color_continuous_scale="Spectral", # Different colors
            mapbox_style="carto-positron",
            zoom=8,
            center={"lat": -1.94, "lon": 30.0},
            opacity=0.7,
            labels={"num_clients": "Clients", "district": "District"},
            title="Vehicle Clients by Rwanda District"
        )

        # Add trace for static labels (no hover needed)
        fig.add_trace(
            go.Scattermapbox(
                lat=label_data["lat"],
                lon=label_data["lon"],
                mode="text",
                text=label_data.apply(lambda r: f"{r['district']}<br>{int(r['num_clients'])}", axis=1),
                textfont=dict(size=10, color="black"),
                hoverinfo='none',
                showlegend=False
            )
        )

        fig.update_layout(margin={"r": 0, "t": 50, "l": 0, "b": 0}, height=800)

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
    from model_generators.clustering.train_cluster import evaluate_clustering_model, _get_config

    # Allow user to switch between balanced (0.68) and optimized (>0.9)
    mode = request.GET.get("mode", "optimized")
    if mode not in ["balanced", "optimized"]:
        mode = "optimized"

    regression_model = _load_or_train_regression_model()
    clustering_model = _load_or_train_clustering_model(mode=mode)

    try:
        evaluations = evaluate_clustering_model(dataset_path=DATASET_PATH, mode=mode)
    except Exception as e:
        evaluations = {"error": str(e)}

    context = {"evaluations": evaluations, "mode": mode}

    if request.method == "POST":
        try:
            year = int(request.POST["year"])
            km = float(request.POST["km"])
            seats = int(request.POST["seats"])
            income = float(request.POST["income"])

            predicted_price = regression_model.predict([[year, km, seats, income]])[0]
            
            # Use same features as evaluation
            features, _ = _get_config(mode)
            pred_input = []
            for f in features:
                if f == "year": pred_input.append(year)
                elif f == "kilometers_driven": pred_input.append(km)
                elif f == "estimated_income": pred_input.append(income)
                elif f == "selling_price": pred_input.append(predicted_price)
            
            cluster_id = int(clustering_model.predict([pred_input])[0])

            # Get cluster mapping consistent with evaluate_clustering_model
            scaler = clustering_model.named_steps["scaler"]
            kmeans = clustering_model.named_steps["kmeans"]
            
            if hasattr(scaler, "inverse_transform"):
                centers_raw = scaler.inverse_transform(kmeans.cluster_centers_)
            else:
                centers_raw = kmeans.cluster_centers_
            
            sorted_indices = centers_raw[:, 0].argsort()
            best_k = len(sorted_indices)
            
            mapping = {}
            if mode == "optimized":
                if best_k == 2:
                    mapping = {int(sorted_indices[0]): "Higher Mileage / Older", int(sorted_indices[1]): "Lower Mileage / Newer"}
                else:
                    mapping = {int(sorted_indices[0]): "Old Vehicle", int(sorted_indices[1]): "Medium Usage", int(sorted_indices[2]): "New / Low Mileage"}
            else: # balanced
                if best_k == 2:
                    mapping = {int(sorted_indices[0]): "Lower Income/Price", int(sorted_indices[1]): "Higher Income/Price"}
                else:
                    mapping = {int(sorted_indices[0]): "Lower", int(sorted_indices[1]): "Middle", int(sorted_indices[2]): "Higher"}

            context.update(
                {
                    "prediction": mapping.get(cluster_id, "Unknown"),
                    "price": predicted_price,
                }
            )
        except Exception as e:
            context["error"] = str(e)

    return render(request, "predictor/clustering_analysis.html", context)
