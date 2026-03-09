from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, Normalizer

def _get_config(mode: str):
    if mode == "optimized":
        return ["year", "kilometers_driven"], Normalizer()
    else:  # balanced
        return ["estimated_income", "selling_price"], StandardScaler()


def _coefficient_of_variation(series: pd.Series) -> float:
    mean = float(series.mean())
    if mean == 0:
        return 0.0
    return float(series.std(ddof=0) / mean * 100)


def _fit_best_kmeans(X: pd.DataFrame, mode: str, k_values: list[int]):
    features, scaler = _get_config(mode)
    X_scaled = scaler.fit_transform(X)

    best = {
        "k": None,
        "silhouette": -1.0,
        "kmeans": None,
    }

    for k in k_values:
        if k <= 1:
            continue

        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=500)
        labels = kmeans.fit_predict(X_scaled)

        score = float(silhouette_score(X_scaled, labels))
        if score > best["silhouette"]:
            best = {"k": k, "silhouette": score, "kmeans": kmeans}

    pipeline = Pipeline([("scaler", scaler), ("kmeans", best["kmeans"])])
    return pipeline, best["k"], round(best["silhouette"], 4)


def train_and_save_clustering_model(dataset_path: str | Path, model_path: str | Path, mode: str = "optimized"):
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    features, _ = _get_config(mode)
    X = df[features]

    pipeline, _best_k, _silhouette = _fit_best_kmeans(X, mode, k_values=[2, 3])

    joblib.dump(pipeline, model_path)
    return pipeline


def evaluate_clustering_model(dataset_path: str | Path, mode: str = "optimized"):
    dataset_path = Path(dataset_path)
    df = pd.read_csv(dataset_path)
    features, _ = _get_config(mode)
    X = df[features]

    pipeline, best_k, silhouette_avg = _fit_best_kmeans(X, mode, k_values=[2, 3])
    labels = pipeline.predict(X)
    df["cluster_id"] = labels

    scaler = pipeline.named_steps["scaler"]
    kmeans = pipeline.named_steps["kmeans"]
    
    # Fix: Normalizer doesn't have inverse_transform
    if hasattr(scaler, "inverse_transform"):
        centers_raw = scaler.inverse_transform(kmeans.cluster_centers_)
    else:
        centers_raw = kmeans.cluster_centers_

    # Dynamic mapping
    sorted_indices = centers_raw[:, 0].argsort()
    if mode == "optimized":
        if best_k == 2:
            cluster_mapping = {
                int(sorted_indices[0]): "Higher Mileage / Older",
                int(sorted_indices[1]): "Lower Mileage / Newer",
            }
        else:
            cluster_mapping = {
                int(sorted_indices[0]): "Old Vehicle",
                int(sorted_indices[1]): "Medium Usage",
                int(sorted_indices[2]): "New / Low Mileage",
            }
    else: # balanced
        if best_k == 2:
            cluster_mapping = {
                int(sorted_indices[0]): "Lower Income/Price",
                int(sorted_indices[1]): "Higher Income/Price",
            }
        else:
            cluster_mapping = {
                int(sorted_indices[0]): "Lower",
                int(sorted_indices[1]): "Middle",
                int(sorted_indices[2]): "Higher",
            }

    df["client_class"] = df["cluster_id"].map(cluster_mapping)
    cv = round(_coefficient_of_variation(df["estimated_income"]), 2)

    cluster_summary = df.groupby("client_class")[features + ["estimated_income", "selling_price"]].mean(numeric_only=True)
    cluster_counts = df["client_class"].value_counts().reset_index()
    cluster_counts.columns = ["client_class", "count"]
    cluster_summary = cluster_summary.reset_index().merge(cluster_counts, on="client_class")

    comparison_df = df[["client_name"] + features + ["client_class"]]

    return {
        "silhouette": silhouette_avg,
        "best_k": best_k,
        "cv": cv,
        "summary": cluster_summary.to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
    }
