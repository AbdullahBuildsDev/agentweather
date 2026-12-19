"""Train and evaluate models per city and metric on a time-based split.

For each city and metric the most recent period is held out. We measure the naive
persistence baseline, train each classical model on the older period, score it on the
hold-out, and keep the best model that beats the baseline. A metrics table is written
for the report and the winning models are saved locally.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from agentweather.config import settings
from agentweather.models import baseline, classical, dataset, evaluate, registry


def evaluate_city_metric(frame: pd.DataFrame, metric: str) -> list[dict] | None:
    """Score the baseline and each model for one city/metric; save the best winner."""
    train_df, test_df = dataset.time_split(frame)
    x_train, y_train = dataset.make_xy(train_df, metric)
    x_test, y_test = dataset.make_xy(test_df, metric)
    if y_train.empty or y_test.empty:
        return None

    scored: dict[str, dict] = {}
    base_pred = baseline.predict(test_df, metric).loc[y_test.index]
    scored["baseline"] = {"scores": evaluate.scores(y_test, base_pred), "model": None}

    for name, model in classical.build_models().items():
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        scored[name] = {"scores": evaluate.scores(y_test, prediction), "model": model}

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


def run(models_dir: Path = settings.MODELS_DIR,
        reports_dir: Path = settings.REPORTS_DIR) -> pd.DataFrame:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for city in settings.CITIES.values():
        frame = dataset.load_processed(city.key)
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
    return report


def main() -> None:
    report = run()
    best = report[report["is_best"]]
    beaten = int(best["beats_baseline"].sum())
    print(report.to_string(index=False))
    print(f"\nBest model beats naive baseline on {beaten}/{len(best)} city-metric targets")


if __name__ == "__main__":
    main()
