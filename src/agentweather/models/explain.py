"""Feature importance for the trained models with SHAP.

For each saved winning model we compute SHAP values on a sample of the most recent data
(a tree explainer for the forest, a linear explainer for ridge) and rank features by mean
absolute SHAP value. This answers which inputs drive each forecast, for the report and the
dashboard.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

from agentweather.config import settings
from agentweather.models import dataset

SAMPLE_SIZE = 500
TOP_N = 10


def _mean_abs_shap(pipeline, features: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value per feature, on the pipeline's preprocessed inputs."""
    preprocess, model = pipeline[:-1], pipeline[-1]
    transformed = preprocess.transform(features)
    if isinstance(model, RandomForestRegressor):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(transformed, check_additivity=False)
    else:
        explainer = shap.LinearExplainer(model, transformed)
        values = explainer.shap_values(transformed)
    # Use the names the preprocessing emits: an imputer can drop an all-NaN column, so the
    # transformed width may be smaller than the input and must not be assumed equal.
    names = preprocess.get_feature_names_out(features.columns)
    return pd.Series(np.abs(values).mean(axis=0), index=names)


def explain_model(pipeline, frame: pd.DataFrame, metric: str,
                  sample_size: int = SAMPLE_SIZE) -> pd.Series:
    """Rank features for one model by importance, highest first."""
    _, test_df = dataset.time_split(frame)
    features, _ = dataset.make_xy(test_df, metric)
    if len(features) > sample_size:
        features = features.sample(sample_size, random_state=settings.RANDOM_STATE)
    return _mean_abs_shap(pipeline, features).sort_values(ascending=False)


def explain_all(models_dir: Path = settings.MODELS_DIR,
                reports_dir: Path = settings.REPORTS_DIR) -> pd.DataFrame:
    """Compute top features for every saved model and write the importance table."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    # Use the same source as training (the feature store, with a regenerate fallback) rather
    # than a processed-Parquet file the new training flow no longer writes.
    from agentweather.pipelines import training_data
    frames, _ = training_data.load_city_training_frames()

    rows: list[dict] = []
    for path in sorted(models_dir.glob("*.joblib")):
        city, metric, model_name = path.stem.split("__")
        ranked = explain_model(joblib.load(path), frames[city], metric)
        for rank, (feature, value) in enumerate(ranked.head(TOP_N).items(), start=1):
            rows.append({
                "city": city,
                "metric": metric,
                "model": model_name,
                "rank": rank,
                "feature": feature,
                "mean_abs_shap": float(value),
            })

    table = pd.DataFrame(rows)
    table.to_csv(reports_dir / "feature_importance.csv", index=False)
    return table


def write_summary(table: pd.DataFrame, reports_dir: Path = settings.REPORTS_DIR,
                  top: int = 5) -> None:
    """Write a readable top-features-per-target markdown summary."""
    lines = ["# Feature importance (SHAP)", "",
             f"Top {top} drivers of each 24h forecast, by mean absolute SHAP value on recent data.",
             ""]
    for (city, metric), group in table.groupby(["city", "metric"], sort=False):
        drivers = ", ".join(group.sort_values("rank").head(top)["feature"])
        lines.append(f"- **{city} / {metric}**: {drivers}")
    lines.append("")
    (reports_dir / "feature_importance.md").write_text("\n".join(lines))


def main() -> None:
    table = explain_all()
    write_summary(table)
    print(f"Explained {table[['city', 'metric']].drop_duplicates().shape[0]} models")


if __name__ == "__main__":
    main()
