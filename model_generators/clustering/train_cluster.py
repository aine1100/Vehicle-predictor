from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEGMENT_FEATURES = ["estimated_income", "selling_price"]


def _coefficient_of_variation(series: pd.Series) -> float:
    mean = float(series.mean())
    if mean == 0:
        return 0.0
    return float(series.std(ddof=0) / mean * 100)


def _fit_best_kmeans(X: pd.DataFrame, k_values: list[int]):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best = {
        "k": None,
        "silhouette": -1.0,
        "kmeans": None,
    }

    # Increased n_init and max_iter for more stable/better results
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


def train_and_save_clustering_model(dataset_path: str | Path, model_path: str | Path):
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    X = df[SEGMENT_FEATURES]

    # Focus on a reasonable range for K
    pipeline, _best_k, _silhouette = _fit_best_kmeans(X, k_values=[2, 3, 4, 5])

    joblib.dump(pipeline, model_path)
    return pipeline


def evaluate_clustering_model(dataset_path: str | Path):
    dataset_path = Path(dataset_path)

    df = pd.read_csv(dataset_path)
    X = df[SEGMENT_FEATURES]

    pipeline, best_k, silhouette_avg = _fit_best_kmeans(X, k_values=[2, 3, 4, 5])
    labels = pipeline.predict(X)
    df["cluster_id"] = labels

    scaler = pipeline.named_steps["scaler"]
    kmeans = pipeline.named_steps["kmeans"]
    centers_raw = scaler.inverse_transform(kmeans.cluster_centers_)

    # Dynamic mapping based on number of clusters found
    sorted_indices = centers_raw[:, 0].argsort()
    if best_k == 3:
        cluster_mapping = {
            int(sorted_indices[0]): "Economy",
            int(sorted_indices[1]): "Standard",
            int(sorted_indices[2]): "Premium",
        }
    else:
        cluster_mapping = {int(idx): f"Segment {i+1}" for i, idx in enumerate(sorted_indices)}

    df["client_class"] = df["cluster_id"].map(cluster_mapping)

    cv_income = round(_coefficient_of_variation(df["estimated_income"]), 2)
    cv_price = round(_coefficient_of_variation(df["selling_price"]), 2)

    cluster_summary = df.groupby("client_class")[SEGMENT_FEATURES].mean(numeric_only=True)
    cluster_counts = df["client_class"].value_counts().reset_index()
    cluster_counts.columns = ["client_class", "count"]
    cluster_summary = cluster_summary.reset_index().merge(cluster_counts, on="client_class")

    comparison_df = df[["client_name", "estimated_income", "selling_price", "client_class"]]

    return {
        "silhouette": silhouette_avg,
        "best_k": best_k,
        "cv_income": cv_income,
        "cv_price": cv_price,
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
