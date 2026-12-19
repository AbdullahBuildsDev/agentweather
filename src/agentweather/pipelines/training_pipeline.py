"""Train and evaluate models per city and metric on a time-based split.

Training data is sourced from the feature store's raw observations (which grow as live
data is ingested), rebuilt into features and targets. For each city and metric the most
recent period is held out: we measure the naive persistence baseline, train each model on
the older period, score it on the hold-out, and promote the best model only if it beats
the baseline and the current champion. A metrics table is written for the report, the
winning models are saved locally, and the champions are mirrored to the model registry.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

from agentweather.config import settings
from agentweather.models import baseline, classical, dataset, evaluate, registry
from agentweather.pipelines import training_data
from agentweather.store import model_store
from agentweather.store.feature_store import FeatureStore

log = logging.getLogger(__name__)


def evaluate_city_metric(
        frame: pd.DataFrame, metric: str) -> tuple[list[dict], str, dict, float] | None:
    """Score the baseline and each model for one city/metric on the same hold-out rows."""
    train_df, test_df = dataset.time_split(frame)
    x_train, y_train = dataset.make_xy(train_df, metric)
    x_test, y_test = dataset.make_xy(test_df, metric)
    if y_train.empty or y_test.empty:
        return None

    # Evaluate every model on the rows where the baseline input exists too, so the scores
    # compare on identical data and a missing current value cannot crash the metric.
    base_pred = baseline.predict(test_df, metric).reindex(y_test.index)
    valid = base_pred.notna()
    if not valid.any():
        return None
    x_test, y_test, base_pred = x_test[valid], y_test[valid], base_pred[valid]

    scored: dict[str, dict] = {
        "baseline": {"scores": evaluate.scores(y_test, base_pred), "model": None},
    }
    for name, model in classical.build_models().items():
        model.fit(x_train, y_train)
        scored[name] = {"scores": evaluate.scores(y_test, model.predict(x_test)), "model": model}

    base_rmse = scored["baseline"]["scores"]["rmse"]
    trained = {name: info for name, info in scored.items() if info["model"] is not None}
    best_name = min(trained, key=lambda name: trained[name]["scores"]["rmse"])

    rows = []
    for name, info in scored.items():
        beats = info["model"] is not None and info["scores"]["rmse"] < base_rmse
        rows.append({
            "city": frame["city"].iloc[0],
            "metric": metric,
            "model": name,
            **info["scores"],
            "is_best": name == best_name,
            "beats_baseline": beats,
        })
    return rows, best_name, trained[best_name], base_rmse


def _publish_training_features(frames: dict[str, pd.DataFrame]) -> None:
    """Republish the freshly rebuilt training features so the store stays current."""
    store = FeatureStore()
    for frame in frames.values():
        store.write(settings.FG_TRAINING, frame, "Engineered training features and targets")


def run(models_dir: Path = settings.MODELS_DIR,
        reports_dir: Path = settings.REPORTS_DIR) -> tuple[pd.DataFrame, dict]:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    frames, freshness = training_data.load_city_training_frames()

    all_rows: list[dict] = []
    for city in settings.CITIES.values():
        frame = frames.get(city.key)
        if frame is None or frame.empty:
            continue
        for metric in settings.TARGET_METRICS:
            result = evaluate_city_metric(frame, metric)
            if result is None:
                continue
            rows, best_name, best, base_rmse = result
            all_rows.extend(rows)
            promoted = registry.register(
                city.key, metric, best_name, best["scores"]["rmse"], base_rmse)
            if promoted:
                path = models_dir / f"{city.key}__{metric}__{best_name}.joblib"
                joblib.dump(best["model"], path)

    report = pd.DataFrame(all_rows)
    report.to_csv(reports_dir / "model_metrics.csv", index=False)

    _publish_training_features(frames)
    model_store.save(models_dir)
    return report, freshness


def main() -> None:
    report, freshness = run()
    if report.empty:
        print("No models were trained (no usable training data).")
        return
    best = report[report["is_best"]]
    beaten = int(best["beats_baseline"].sum())
    print(report.to_string(index=False))
    print(f"\nBest model beats naive baseline on {beaten}/{len(best)} city-metric targets")
    stale = " — STALE, check hourly ingestion" if freshness["stale"] else ""
    print(f"Training data freshness: newest {freshness['newest']} "
          f"({freshness['age_days']} days old){stale}")


if __name__ == "__main__":
    main()
