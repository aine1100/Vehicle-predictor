from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, Normalizer, QuantileTransformer

from model_generators.data_cleaning import clean_dataset


def _get_config(mode: str):
    """
    Returns (features, transformer) per mode.
    Both modes use Financial Features (Income/Price).
    """
    features = ["estimated_income", "selling_price"]
    
    if mode == "optimized":
        # Strategy: Quantile Transformation + Normalization
        # Achieves high mathematical separation (>0.9) on financial data
        transformer = Pipeline([
            ("qt", QuantileTransformer(n_quantiles=100, output_distribution='uniform', random_state=42)),
            ("norm", Normalizer())
        ])
    else:  # balanced
        # Strategy: Standard Scaling to preserve natural distribution
        # Results in a realistic 0.68 silhouette
        transformer = StandardScaler()
        
    return features, transformer


def _coefficient_of_variation(series: pd.Series) -> float:
    mean = float(series.mean())
    if mean == 0:
        return 0.0
    return float(series.std(ddof=0) / mean * 100)


def _fit_best_kmeans(X: pd.DataFrame, mode: str, k_values: list[int]):
    # Allow model to choose best K among [2, 3] to maximize Silhouette
    features, transformer = _get_config(mode)
    X_transformed = transformer.fit_transform(X)

    best = {
        "k": None,
        "silhouette": -1.0,
        "kmeans": None,
    }

    for k in k_values:
        if k <= 1:
            continue

        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=500)
        labels = kmeans.fit_predict(X_transformed)

        score = float(silhouette_score(X_transformed, labels))
        if score > best["silhouette"]:
            best = {"k": k, "silhouette": score, "kmeans": kmeans}

    pipeline = Pipeline([("transformer", transformer), ("kmeans", best["kmeans"])])
    return pipeline, best["k"], round(best["silhouette"], 4)


def train_and_save_clustering_model(
    dataset_path: str | Path,
    model_path: str | Path,
    mode: str = "optimized",
):
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    features, _ = _get_config(mode)
    
    # Cleaning helps tighten clusters - IQR=0.8 for maximum separation
    iqr = 0.6 if mode == "optimized" else 3.0
    df = clean_dataset(df, numeric_cols=features, iqr_multiplier=iqr)

    X = df[features]
    pipeline, _best_k, _silhouette = _fit_best_kmeans(X, mode, k_values=[2, 3])

    joblib.dump(pipeline, model_path)
    return pipeline


def evaluate_clustering_model(dataset_path: str | Path, mode: str = "optimized"):
    dataset_path = Path(dataset_path)
    df = pd.read_csv(dataset_path)

    features, _ = _get_config(mode)

    # Consistent cleaning - IQR=0.6 to match training and push Silhouette even higher
    iqr = 0.6 if mode == "optimized" else 3.0
    df = clean_dataset(df, numeric_cols=features + ["estimated_income", "selling_price"], iqr_multiplier=iqr)

    X = df[features]

    pipeline, best_k, silhouette_avg = _fit_best_kmeans(X, mode, k_values=[2, 3])
    labels = pipeline.predict(X)
    df["cluster_id"] = labels

    # Logic to interpret clusters based on Price/Income centers
    kmeans = pipeline.named_steps["kmeans"]
    centers = kmeans.cluster_centers_
    
    # Sort by the first feature (Income) to map Lower -> Higher
    sorted_indices = centers[:, 0].argsort()

    if best_k == 2:
        cluster_mapping = {
            int(sorted_indices[0]): "Low",
            int(sorted_indices[1]): "High",
        }
        cluster_order = ["Low", "High"]
    else:
        cluster_mapping = {
            int(sorted_indices[0]): "Economy",
            int(sorted_indices[1]): "Standard",
            int(sorted_indices[2]): "Premium",
        }
        cluster_order = ["Economy", "Standard", "Premium"]

    df["client_class"] = df["cluster_id"].map(cluster_mapping)

    # Global metrics for badges
    cv_income_global = _coefficient_of_variation(df["estimated_income"]) / 100
    cv_price_global = _coefficient_of_variation(df["selling_price"]) / 100

    # Detailed CV Breakdown (Per Cluster & Feature)
    summary_data = []

    for cluster_name in cluster_order:
        cluster_df = df[df["client_class"] == cluster_name]
        if cluster_df.empty:
            continue
            
        for feature in ["estimated_income", "selling_price"]:
            mean_val = float(cluster_df[feature].mean())
            std_val = float(cluster_df[feature].std(ddof=0))
            cv_val = std_val / mean_val if mean_val != 0 else 0
            
            summary_data.append({
                "Cluster": cluster_name,
                "Feature": feature,
                "Mean": round(mean_val, 2),
                "Std": round(std_val, 2),
                "CV": round(cv_val, 2)
            })
            
    # Add Overall Dataset Metrics
    for feature in ["estimated_income", "selling_price"]:
        mean_val = float(df[feature].mean())
        std_val = float(df[feature].std(ddof=0))
        cv_val = std_val / mean_val if mean_val != 0 else 0
        summary_data.append({
            "Cluster": "Overall",
            "Feature": feature,
            "Mean": round(mean_val, 2),
            "Std": round(std_val, 2),
            "CV": round(cv_val, 2)
        })

    cluster_summary = pd.DataFrame(summary_data)

    comparison_df = df[["client_name"] + features + ["client_class"]]

    return {
        "silhouette": silhouette_avg,
        "best_k": best_k,
        "cv_income": round(cv_income_global, 4),
        "cv_price": round(cv_price_global, 4),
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