"""Train and evaluate models per city and metric with honest, leakage-safe methodology.

Training data is sourced from the feature store's raw observations (which grow as live
data is ingested), rebuilt into features and targets. For each city and metric the series
is split chronologically into train / validation / test with a purge gap at each boundary.
The model family is chosen on validation, then refit on train+validation and reported on
the untouched test window alongside two references (persistence and hour-of-day
climatology). A challenger is promoted only if it beats both references and the current
champion scored on the same test window. The brief asks for "better on validation"; the test
window is the stricter check, because it never takes part in choosing the family. The shipped
model is then refit on all data. The MLP and SARIMAX families are scored on the same rows as
benchmarks and are not promoted. Wind
direction is scored with wrap-aware angular error. A metrics table and a written summary
are generated from the results, so nothing is hand-maintained.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

from agentweather.config import settings
from agentweather.models import (
    baseline,
    classical,
    dataset,
    deep,
    evaluate,
    registry,
    statistical,
)
from agentweather.pipelines import training_data
from agentweather.store import model_store

log = logging.getLogger(__name__)

HORIZON = settings.FORECAST_HORIZON_HOURS
# A re-fit of an unchanged champion family is published to the cloud registry at most this
# often; a new champion or a change of family is published straight away.
REFRESH_PUBLISH_DAYS = 7


def evaluate_city_metric(frame: pd.DataFrame, metric: str,
                         champion_name: str | None = None) -> dict | None:
    """Select on validation, report on test, and decide promotion for one city/metric."""
    circular = metric in settings.CIRCULAR_METRICS
    dev, test = dataset.time_split(frame, purge=HORIZON)
    train, val = dataset.time_split(dev, purge=HORIZON)

    x_train, y_train = dataset.make_xy(train, metric)
    x_val, y_val = dataset.make_xy(val, metric)
    x_dev, y_dev = dataset.make_xy(dev, metric)
    x_test, y_test = dataset.make_xy(test, metric)
    if y_train.empty or y_val.empty or y_dev.empty or y_test.empty:
        return None

    # 1) Choose the model family on the validation split (never on test).
    val_rmse: dict[str, float] = {}
    for name, model in classical.build_models().items():
        model.fit(x_train, y_train)
        val_rmse[name] = evaluate.scores(y_val, model.predict(x_val), circular)["rmse"]
    best_name = min(val_rmse, key=val_rmse.get)

    # 2) Report every model and both baselines on identical test rows: those where the
    #    persistence input (the current value) exists, so a gap cannot skew the comparison.
    base_pred = baseline.predict(test, metric).reindex(y_test.index)
    valid = base_pred.notna()
    if not valid.any():
        return None
    y_eval = y_test[valid]
    clim_pred = baseline.climatology(dev, test, metric).reindex(y_test.index)

    report_scores = {
        "baseline": evaluate.scores(y_eval, base_pred[valid], circular),
        "climatology": evaluate.scores(y_eval, clim_pred[valid], circular),
    }
    family_of = {"baseline": "reference", "climatology": "reference"}
    for name, model in classical.build_models().items():
        model.fit(x_dev, y_dev)
        pred = pd.Series(model.predict(x_test), index=y_test.index)
        report_scores[name] = evaluate.scores(y_eval, pred[valid], circular)
        family_of[name] = "classical"

    # Deep-learning and statistical families: benchmarks scored on the same test rows so all
    # three families are compared against the baselines. They are reported only - the
    # promotion gate stays classical, so inference and the live bundle are unaffected.
    for name, model in deep.build_models().items():
        model.fit(x_dev, y_dev)
        pred = pd.Series(model.predict(x_test), index=y_test.index)
        report_scores[name] = evaluate.scores(y_eval, pred[valid], circular)
        family_of[name] = "deep"

    # SARIMAX is a rolling-origin forecast (one 24h-ahead value per test row, from data up to
    # that row), so it covers the same rows as the others. If it cannot cover them all it is
    # reported as unavailable rather than scored on a different set of rows.
    sarimax = statistical.predict_targets(dev, test, metric, HORIZON)
    if sarimax is not None:
        sarimax = sarimax.reindex(y_test.index)
        if sarimax[valid].notna().all():
            report_scores["sarimax"] = evaluate.scores(y_eval, sarimax[valid], circular)
            family_of["sarimax"] = "statistical"
        else:
            log.warning("SARIMAX did not cover every test row for %s; benchmark skipped", metric)

    base_rmse = report_scores["baseline"]["rmse"]
    clim_rmse = report_scores["climatology"]["rmse"]
    chal_rmse = report_scores[best_name]["rmse"]

    # 3) Promote only if the challenger beats both references (persistence and climatology)
    #    and the current champion. The champion is compared by its registered config retrained
    #    on the same dev split and scored on the same test rows - so both are out-of-sample and
    #    the comparison is fair (never the shipped all-data model scored in-sample on itself).
    gate_reference = min(base_rmse, clim_rmse)
    champ_rmse = report_scores[champion_name]["rmse"] if champion_name in report_scores else None
    same_family = champion_name is not None and best_name == champion_name
    promote = registry.should_promote(chal_rmse, gate_reference, champ_rmse, same_family)

    # 4) The shipped model is refit on all available rows.
    production = classical.build_models()[best_name]
    x_full, y_full = dataset.make_xy(frame, metric)
    production.fit(x_full, y_full)

    rows = []
    for name, s in report_scores.items():
        family = family_of[name]
        is_model = family != "reference"
        rows.append({
            "city": frame["city"].iloc[0],
            "metric": metric,
            "model": name,
            "family": family,
            **s,
            "circular": circular,
            "baseline_rmse": base_rmse,
            "climatology_rmse": clim_rmse,
            "is_best": name == best_name,
            "beats_baseline": is_model and s["rmse"] < base_rmse,
            "beats_climatology": is_model and s["rmse"] < clim_rmse,
            "low_skill": name == best_name and s["r2"] < settings.LOW_SKILL_R2,
        })
    return {"rows": rows, "best_name": best_name, "production": production,
            "promote": promote, "chal_rmse": chal_rmse, "base_rmse": base_rmse}


def _save_champion(models_dir: Path, city: str, metric: str, result: dict) -> None:
    for stale in models_dir.glob(f"{city}__{metric}__*.joblib"):
        stale.unlink()
    path = models_dir / f"{city}__{metric}__{result['best_name']}.joblib"
    joblib.dump(result["production"], path)
    registry.set_champion(city, metric, result["best_name"],
                          result["chal_rmse"], result["base_rmse"])


def _should_publish(restore_status: str, switched: list[str], refreshed: list[str],
                    models_dir: Path) -> tuple[bool, str]:
    """Whether to create a new registry version, and why (or why not).

    Every publish adds a version, so one is made when something worth keeping changed: no
    bundle exists yet, a champion is new or switched family, or re-fitted champions have gone
    a week without a publish.
    """
    if restore_status == "missing":
        return True, "no cloud bundle exists yet"
    if switched:
        return True, "champion changed for " + ", ".join(switched)
    age = model_store.published_age_days(models_dir)
    if refreshed and (age is None or age >= REFRESH_PUBLISH_DAYS):
        return True, f"weekly refresh of {len(refreshed)} re-fitted champion(s)"
    return False, "no champion changed"


def _write_metrics_markdown(report: pd.DataFrame, path: Path) -> None:
    best = report[report["is_best"]]
    n = len(best)
    beats_p = int(best["beats_baseline"].sum())
    beats_c = int(best["beats_climatology"].sum())
    low = int(best["low_skill"].sum())

    lines = [
        "# Model results",
        "",
        ("Best model per city and metric on a time-based hold-out (most recent "
        f"{int(settings.TEST_FRACTION * 100)}% of history), selected on a separate "
        "validation split and reported on the untouched test window. Two references are "
        "shown: naive 24h persistence and an hour-of-day climatology. Wind direction uses "
        f"wrap-aware angular error. Targets with R2 below {settings.LOW_SKILL_R2} are "
        "marked low-skill: they may beat persistence on error yet explain little, so their "
        "forecasts are weak and surfaced as such."),
        "",
        "This file is generated by the training pipeline; do not edit it by hand.",
        "",
        ("| City | Metric | Best model | RMSE | MAE | R2 | Persistence RMSE | "
        "Climatology RMSE | Beats persist. | Beats clim. | Skill |"),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in best.iterrows():
        lines.append(
            f"| {r['city']} | {r['metric']} | {r['model']} | {r['rmse']:.3f} | "
            f"{r['mae']:.3f} | {r['r2']:.3f} | {r['baseline_rmse']:.3f} | "
            f"{r['climatology_rmse']:.3f} | {'yes' if r['beats_baseline'] else 'no'} | "
            f"{'yes' if r['beats_climatology'] else 'no'} | "
            f"{'low' if r['low_skill'] else 'ok'} |")
    lines += [
        "",
        f"- Beats naive persistence on error: **{beats_p}/{n}**.",
        f"- Beats the hour-of-day climatology on error: **{beats_c}/{n}**.",
        (f"- Low-skill targets (R2 < {settings.LOW_SKILL_R2}): **{low}/{n}** - "
        "forecasts here are weak and flagged in the dashboard and report."),
    ]
    path.write_text("\n".join(lines) + "\n")


def run(models_dir: Path = settings.MODELS_DIR,
        reports_dir: Path = settings.REPORTS_DIR) -> tuple[pd.DataFrame, dict, bool]:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Restore the champions (and registry index) so the promotion gate compares against the
    # real current champions on a fresh runner, and non-promoted targets keep their model.
    restore_status = model_store.load(models_dir)

    frames, freshness = training_data.load_city_training_frames()

    all_rows: list[dict] = []
    switched: list[str] = []      # new champion, or a different family than before
    refreshed: list[str] = []     # same family, re-fitted on newer data
    for city in settings.CITIES.values():
        frame = frames.get(city.key)
        if frame is None or frame.empty:
            continue
        for metric in settings.TARGET_METRICS:
            champion_name = (registry.champion_entry(city.key, metric) or {}).get("model")
            if champion_name and not (
                    models_dir / f"{city.key}__{metric}__{champion_name}.joblib").exists():
                # The champion is registered but its artifact is gone: treat it as absent so
                # this run re-establishes a champion instead of keeping a phantom one.
                champion_name = None
            result = evaluate_city_metric(frame, metric, champion_name)
            if result is None:
                continue
            all_rows.extend(result["rows"])
            if result["promote"]:
                _save_champion(models_dir, city.key, metric, result)
                changed = champion_name != result["best_name"]
                (switched if changed else refreshed).append(f"{city.key}/{metric}")

    report = pd.DataFrame(all_rows)
    # Only overwrite the reports when this run actually produced results, so a run that finds
    # no usable data does not wipe the last good metrics table.
    if not report.empty:
        report.to_csv(reports_dir / "model_metrics.csv", index=False)
        _write_metrics_markdown(report, reports_dir / "model_metrics.md")
        # Regenerate the SHAP report from the champions just saved, so the explainability
        # report never lags behind a retrain. Best-effort: a failure here must not fail
        # training, and it is skipped when no champion artifacts are present.
        if any(models_dir.glob("*.joblib")):
            try:
                from agentweather.models import explain
                explain.write_summary(explain.explain_all(models_dir, reports_dir), reports_dir)
            except Exception as exc:  # noqa: BLE001 - the metrics report is the priority
                log.warning("feature importance not regenerated (%s)", exc)

    # Publish to the cloud registry unless an existing bundle could not be restored: there the
    # artifacts here cover only this run's promotions, so publishing would overwrite the full
    # cloud bundle with a partial one. A first-run bootstrap ("missing") and a local-only run
    # ("offline") both publish normally, so the loop is never stuck waiting for a bundle.
    publish_ok = True
    if restore_status == "error":
        log.error("an existing champion bundle could not be restored from the cloud; keeping "
                  "local artifacts and skipping the cloud publish to avoid a partial bundle")
        publish_ok = False
        freshness["registry"] = "publish skipped: could not restore the existing bundle"
    else:
        publish, why = _should_publish(restore_status, switched, refreshed, models_dir)
        if not publish:
            freshness["registry"] = f"not published: {why}"
        elif model_store.save(models_dir):
            freshness["registry"] = f"published a new version: {why}"
        else:
            freshness["registry"] = f"wanted to publish ({why}) but nothing was uploaded"

    return report, freshness, publish_ok


def main() -> None:
    report, freshness, publish_ok = run()
    if report.empty:
        print("No models were trained (no usable training data).")
        sys.exit(1)
    best = report[report["is_best"]]
    n = len(best)
    print(report.to_string(index=False))
    print(f"\nBest model beats persistence on {int(best['beats_baseline'].sum())}/{n}, "
          f"climatology on {int(best['beats_climatology'].sum())}/{n}; "
          f"{int(best['low_skill'].sum())}/{n} low-skill")
    stale = " - STALE, check hourly ingestion" if freshness["stale"] else ""
    print(f"Training data freshness: newest {freshness['newest']} "
          f"({freshness['age_days']} days old){stale}")
    print(f"Engineered features: {freshness.get('features', {})}")
    print(f"Model registry: {freshness.get('registry', 'unchanged')}")

    if not publish_ok:
        print("ERROR: champions were not published to the cloud registry (restore failed); "
              "the local artifacts and CI build artifact hold this run's models.",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
