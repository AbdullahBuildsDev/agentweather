"""Agent inference, alert rules, report fallback, drift and graph wiring (offline)."""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from agentweather.agents import (
    alert_agent,
    drift_agent,
    forecast_agent,
    graph,
    persist,
    report_agent,
)
from agentweather.config import settings
from agentweather.models import inference, registry
from agentweather.monitoring import drift


def _live(city: str = "islamabad", aqi: float = 160.0, temp: float = 20.0) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=30, freq="h", tz="UTC")
    frame = pd.DataFrame({"city": city, "timestamp": idx})
    for metric in settings.TARGET_METRICS:
        frame[metric] = 1.0
    frame["aqi"] = aqi
    frame["temperature"] = temp
    return frame


def _fake_store_factory(frames: dict):
    class _FakeStore:
        def read(self, name):
            return frames.get(name)
    return lambda *a, **k: _FakeStore()


# --- inference ----------------------------------------------------------------

def test_inference_falls_back_to_baseline_when_no_champion(tmp_path):
    out = inference.forecast_city(_live(), "islamabad",
                                  models_dir=tmp_path, reports_dir=tmp_path)
    aqi = out["metrics"]["aqi"]
    assert aqi["model"] == "baseline"       # no champion -> persistence
    assert aqi["value"] == 160.0            # the current value carried forward
    assert out["horizon_hours"] == settings.FORECAST_HORIZON_HOURS


def test_inference_flags_stale_data(tmp_path):
    out = inference.forecast_city(_live(), "islamabad",   # _live() is dated well in the past
                                  models_dir=tmp_path, reports_dir=tmp_path)
    assert out["stale"] is True
    assert out["data_age_hours"] > settings.LIVE_STALE_HOURS

    fresh = _live()
    fresh["timestamp"] = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=30, freq="h")
    out2 = inference.forecast_city(fresh, "islamabad", models_dir=tmp_path, reports_dir=tmp_path)
    assert out2["stale"] is False


def test_inference_never_invents_a_missing_metric(tmp_path):
    frame = _live()
    frame["aqi"] = np.nan                    # no current value to persist
    out = inference.forecast_city(frame, "islamabad",
                                  models_dir=tmp_path, reports_dir=tmp_path)
    assert out["metrics"]["aqi"]["value"] is None
    assert out["metrics"]["aqi"]["model"] is None


# --- alerts -------------------------------------------------------------------

def _state(**values):
    metrics = {m: {"value": v, "low_skill": False} for m, v in values.items()}
    return {"forecasts": {"islamabad": {"metrics": metrics}}}


def _by_audience(alerts, metric):
    return {a["audience"]: a["severity"] for a in alerts if a["metric"] == metric}


def test_alert_keeps_the_strongest_rule_per_metric_and_audience():
    alerts = alert_agent.alert_node(_state(aqi=160.0, temperature=20.0))["alerts"]
    # 160 crosses the 101 and 151 rules; each audience keeps its most severe match only,
    # and nothing reaches the 201 severe rule.
    assert _by_audience(alerts, "aqi") == {
        "sensitive": "warning", "public": "warning", "outdoor_workers": "advisory"}
    assert not any(a["metric"] == "temperature" for a in alerts)  # 20C triggers nothing


def test_one_hazard_can_alert_several_audiences_at_the_right_severity():
    alerts = alert_agent.alert_node(_state(aqi=250.0, temperature=41.0))["alerts"]
    assert set(_by_audience(alerts, "aqi").values()) == {"severe"}
    assert set(_by_audience(alerts, "aqi")) == {"public", "sensitive", "outdoor_workers"}
    heat = _by_audience(alerts, "temperature")
    assert heat["public"] == "warning" and heat["outdoor_workers"] == "warning"
    assert heat["sensitive"] == "advisory"


def test_cold_and_dry_air_trigger_below_threshold_rules():
    cold = alert_agent.alert_node(_state(temperature=-2.0, humidity=15.0))["alerts"]
    assert _by_audience(cold, "temperature")["public"] == "warning"       # freezing
    assert "outdoor_workers" in _by_audience(cold, "temperature")          # cold advisory too
    assert _by_audience(cold, "humidity") == {"sensitive": "advisory"}     # very dry
    mild = alert_agent.alert_node(_state(temperature=12.0, humidity=50.0))["alerts"]
    assert mild == []


def test_every_metric_but_the_bearing_has_a_hazard_rule():
    covered = {r.metric for r in settings.ALERT_RULES}
    assert covered == set(settings.TARGET_METRICS) - {"wind_direction"}
    assert {r.audience for r in settings.ALERT_RULES} == {"public", "sensitive",
                                                          "outdoor_workers"}


def test_rain_probability_and_humidity_rules_fire_at_their_thresholds():
    alerts = alert_agent.alert_node(_state(precipitation_probability=90.0, humidity=95.0))
    assert _by_audience(alerts["alerts"], "precipitation_probability") == {"public": "advisory"}
    assert _by_audience(alerts["alerts"], "humidity") == {"sensitive": "advisory"}


def test_wind_alert_carries_the_wind_direction():
    alerts = alert_agent.alert_node(_state(wind_speed=45.0, wind_direction=315.0))["alerts"]
    wind = [a for a in alerts if a["metric"] == "wind_speed"]
    assert wind and all(a["detail"] == "from NW (315°)" for a in wind)
    assert not any(a["metric"] == "wind_direction" for a in alerts)


def test_one_bad_value_does_not_drop_the_other_alerts():
    out = alert_agent.alert_node(_state(aqi=250.0, temperature="oops", uv_index=12.0))
    assert _by_audience(out["alerts"], "aqi")["public"] == "severe"        # still fires
    assert _by_audience(out["alerts"], "uv_index")["public"] == "warning"  # still fires
    assert not any(a["metric"] == "temperature" for a in out["alerts"])
    assert any("unusable temperature" in e for e in out["errors"])         # and it is recorded


def test_alert_skips_metrics_with_no_value():
    state = {"forecasts": {"lahore": {"metrics": {"aqi": {"value": None}}}}}
    assert alert_agent.alert_node(state)["alerts"] == []


def test_alert_ignores_a_nan_value_instead_of_firing():
    # nan < threshold is False, so without the finite guard a NaN would fire a false alert.
    state = {"forecasts": {"islamabad": {"metrics": {"aqi": {"value": float("nan")}}}}}
    assert alert_agent.alert_node(state)["alerts"] == []


def test_champion_declines_when_a_required_feature_is_missing(monkeypatch, tmp_path):
    model = LinearRegression().fit(pd.DataFrame({"a": [0.0, 1.0], "b": [0.0, 1.0]}), [0.0, 2.0])
    joblib.dump(model, tmp_path / "islamabad__aqi__ridge.joblib")
    monkeypatch.setattr(inference.registry, "champion_entry", lambda c, m: {"model": "ridge"})
    out = inference.forecast_city(_live(), "islamabad",     # _live() has no columns a/b
                                  models_dir=tmp_path, reports_dir=tmp_path)
    # the imputer must not invent the missing features: fall back to the real current value
    assert out["metrics"]["aqi"]["model"] == "baseline"
    assert out["metrics"]["aqi"]["value"] == 160.0


def test_champion_output_is_clipped_to_the_physical_range(monkeypatch, tmp_path):
    model = LinearRegression().fit(pd.DataFrame({"f": [0.0, 1.0]}), [-50.0, -50.0])
    joblib.dump(model, tmp_path / "islamabad__humidity__ridge.joblib")
    monkeypatch.setattr(inference.registry, "champion_entry", lambda c, m: {"model": "ridge"})
    frame = _live()
    frame["f"] = 1.0
    out = inference.forecast_city(frame, "islamabad", models_dir=tmp_path, reports_dir=tmp_path)
    assert out["metrics"]["humidity"]["model"] == "ridge"
    assert out["metrics"]["humidity"]["value"] == 0.0   # -50 clipped up to the 0..100 floor


# --- report -------------------------------------------------------------------

def test_report_template_uses_real_numbers_without_an_llm(monkeypatch):
    monkeypatch.setattr(report_agent.llm, "complete", lambda *a, **k: None)  # LLM unavailable
    state = {
        "forecasts": {"islamabad": {"as_of": "2026-01-01T00:00:00+00:00",
                                    "horizon_hours": 24,
                                    "metrics": {"temperature": {"value": 31.4},
                                                "aqi": {"value": 160.0}}}},
        "alerts": [{"city": "islamabad", "message": "Air quality is unhealthy.",
                    "severity": "warning", "audience": "public"}],
    }
    report = report_agent.report_node(state)["reports"]["islamabad"]
    assert "31.4" in report and "160" in report
    assert "unhealthy" in report.lower()


def test_report_falls_back_when_the_llm_drops_a_number(monkeypatch):
    monkeypatch.setattr(report_agent.llm, "complete",
                        lambda *a, **k: "Mild and pleasant, nothing notable to report.")
    state = {"forecasts": {"islamabad": {"metrics": {"temperature": {"value": 31.4}}}}}
    out = report_agent.report_node(state)
    assert "31.4" in out["reports"]["islamabad"]            # template used, real number kept
    assert any("rejected" in e and "missing value" in e for e in out["errors"])


# --- drift --------------------------------------------------------------------

def test_psi_is_near_zero_for_the_same_distribution_and_high_for_a_shift():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 1, 2000))
    same = pd.Series(rng.normal(0, 1, 2000))
    shifted = pd.Series(rng.normal(4, 1, 2000))
    assert drift.psi(base, same) < 0.1
    assert drift.psi(base, shifted) > settings.PSI_THRESHOLD


def test_drift_reports_insufficient_data_rather_than_false_calm():
    small = pd.DataFrame({"temperature": [1.0, 2.0, 3.0]})
    result = drift.data_drift(small, small, metrics=["temperature"])
    assert result["temperature"]["status"] == "insufficient_data"


def test_season_months_wraps_around_the_year():
    assert drift_agent._season_months({12}) == {11, 12, 1}
    assert drift_agent._season_months({1}) == {12, 1, 2}
    assert drift_agent._season_months({6}) == {5, 6, 7}


def test_drift_uses_a_same_season_reference_and_ignores_off_season(monkeypatch):
    def block(start, end, mean, seed):
        ts = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
        return pd.DataFrame({"city": "islamabad", "timestamp": ts,
                             "temperature": np.random.default_rng(seed).normal(mean, 1, len(ts))})

    winter_before = block("2024-12-01", "2025-03-01", 10.0, 1)     # earlier winter
    winter_now = block("2025-12-01", "2026-01-13", 10.0, 2)        # this winter, before the week
    summer = block("2025-06-01", "2025-09-01", 30.0, 3)            # opposite season, very different
    current = block("2026-01-13", "2026-01-20", 10.0, 4)           # the week being checked
    raw = pd.concat([summer, winter_before, winter_now, current], ignore_index=True)
    monkeypatch.setattr(drift_agent, "FeatureStore", _fake_store_factory({settings.FG_RAW: raw}))
    result = drift_agent.drift_node({})["drift"]["islamabad"]["temperature"]
    # the off-season summer rows must not count as drift against a winter week
    assert result["status"] == "ok"
    assert result["threshold"] >= settings.PSI_THRESHOLD


def _autocorrelated_weather(weeks: int, seed: int = 0) -> pd.DataFrame:
    """Hourly series that drifts slowly, like real weather: weeks differ from the long-run mix."""
    rng = np.random.default_rng(seed)
    values = np.zeros(weeks * 168)
    for i in range(1, len(values)):
        values[i] = 0.995 * values[i - 1] + rng.normal(0, 0.35)
    return pd.DataFrame({"temperature": values})


def test_ordinary_weeks_are_not_flagged_but_a_real_shift_is():
    series = _autocorrelated_weather(weeks=140)
    reference = series.iloc[: 100 * 168]
    fixed_flags = calibrated_flags = 0
    held_out = [series.iloc[(100 + k) * 168:(101 + k) * 168] for k in range(40)]
    for week in held_out:
        fixed_flags += drift.psi(reference["temperature"], week["temperature"]) > settings.PSI_THRESHOLD
        calibrated_flags += drift.data_drift(reference, week, ["temperature"])["temperature"]["status"] == "drift"
    # A fixed 0.2 cut-off calls most ordinary weeks drift; the calibrated one rarely does.
    assert fixed_flags >= 0.5 * len(held_out)
    assert calibrated_flags <= 0.2 * len(held_out)

    shifted = held_out[0].assign(temperature=held_out[0]["temperature"] + 12.0)
    result = drift.data_drift(reference, shifted, ["temperature"])["temperature"]
    assert result["status"] == "drift" and result["psi"] > result["threshold"]


def test_drift_is_insufficient_when_the_reference_is_too_short_to_calibrate():
    series = _autocorrelated_weather(weeks=6)           # fewer than MIN_NULL_WINDOWS weeks
    week = series.iloc[-168:]
    out = drift.data_drift(series.iloc[:-168], week, ["temperature"])["temperature"]
    assert out == {"psi": None, "threshold": None, "status": "insufficient_data"}


def test_psi_is_insufficient_for_a_zero_inflated_reference():
    # >90% zeros (e.g. hourly precipitation): the quantile bins collapse to one, so PSI
    # cannot detect a shift. Report that honestly instead of a false 0.0 "no drift".
    ref = pd.Series([0.0] * 190 + list(np.linspace(1, 10, 10)))
    cur = pd.Series(list(np.linspace(1, 10, 60)))   # all non-zero: a genuine shift
    assert np.isnan(drift.psi(ref, cur))


# --- persistence --------------------------------------------------------------

def _forecast_ledger():
    return {"forecasts": {"islamabad": {
        "as_of": "2026-01-01T00:00:00+00:00", "horizon_hours": 24,
        "stale": False, "data_age_hours": 1.0,
        "metrics": {"aqi": {"value": 160.0, "model": "ridge"},
                    "temperature": {"value": 10.0, "model": "baseline"}}}}}


def test_persist_flattens_the_ledger_into_one_row_per_city():
    df = persist.forecast_rows(_forecast_ledger())
    assert len(df) == 1
    row = df.iloc[0]
    assert row["city"] == "islamabad"
    assert row["aqi"] == 160.0 and row["aqi_model"] == "ridge"
    # the row is keyed by the time it is a forecast for: run time + 24h
    assert pd.Timestamp(row["timestamp"]) == pd.Timestamp("2026-01-02T00:00:00+00:00")


def test_persist_writes_through_the_store():
    written = {}

    class FakeStore:
        def write(self, name, frame, description=""):
            written[name] = frame
            return len(frame)

    count = persist.persist(_forecast_ledger(), store=FakeStore())
    assert count == 1
    assert settings.FG_FORECASTS in written


def test_persist_of_an_empty_ledger_writes_nothing():
    assert persist.persist({"forecasts": {}}, store=None) == 0


# --- graph end to end ---------------------------------------------------------

def test_graph_runs_end_to_end_offline(monkeypatch):
    monkeypatch.setattr(registry, "champion_entry", lambda *a, **k: None)  # force baseline
    monkeypatch.setattr(forecast_agent, "load_live_frames",
                        lambda *a, **k: {"islamabad": _live()})
    monkeypatch.setattr(report_agent.llm, "complete", lambda *a, **k: None)
    monkeypatch.setattr(drift_agent, "FeatureStore",
                        _fake_store_factory({settings.FG_RAW: _live()}))

    ledger = graph.run(as_of="2026-01-01T00:00:00+00:00")
    assert "islamabad" in ledger["forecasts"]
    assert ledger["forecasts"]["islamabad"]["metrics"]["aqi"]["value"] == 160.0
    assert any(a["metric"] == "aqi" for a in ledger["alerts"])
    assert ledger["reports"]["islamabad"]
    assert "islamabad" in ledger["drift"]


def test_baseline_path_declines_an_out_of_range_reading(tmp_path):
    frame = _live()
    frame["humidity"] = 250.0        # a bad reading carried into the live row
    out = inference.forecast_city(frame, "islamabad", models_dir=tmp_path, reports_dir=tmp_path)
    assert out["metrics"]["humidity"]["value"] is None
    assert out["metrics"]["humidity"]["model"] is None
    assert out["metrics"]["aqi"]["value"] == 160.0     # valid metrics are unaffected


# --- report faithfulness ------------------------------------------------------

def _facts_forecast():
    metrics = {"aqi": 163.0, "temperature": 9.3, "humidity": 62.0, "wind_speed": 4.5}
    return {"as_of": "2026-01-01T00:00:00+00:00", "horizon_hours": 24,
            "metrics": {m: {"value": v, "model": "ridge"} for m, v in metrics.items()}}


def test_faithful_text_is_accepted_with_or_without_trailing_zeros():
    fc = _facts_forecast()
    ok = "In the next 24 hours: AQI 163, temperature 9.30 C, humidity 62%, winds 4.5 km/h."
    assert report_agent.unfaithful_reason(ok, fc, []) is None


def test_a_wrong_value_that_contains_the_right_digits_is_rejected():
    fc = _facts_forecast()
    wrong = "AQI 163, temperature 29.3 C, humidity 62%, winds 4.5 km/h."   # 9.3 is a substring
    assert "unexpected number 29.3" == report_agent.unfaithful_reason(wrong, fc, [])


def test_invented_numbers_and_ranges_are_rejected():
    fc = _facts_forecast()
    base = "AQI 163, temperature 9.3, humidity 62, winds 4.5."
    assert report_agent.unfaithful_reason(base + " A 90% chance of storms.", fc, [])
    assert report_agent.unfaithful_reason(base + " Gusts of 5-10 km/h.", fc, [])
    assert report_agent.unfaithful_reason(base, fc, []) is None


def test_a_rounded_value_or_a_dropped_headline_value_is_rejected():
    fc = _facts_forecast()
    assert "unexpected number 9" == report_agent.unfaithful_reason(
        "AQI 163, temperature 9, humidity 62, winds 4.5.", fc, [])
    assert "missing value 9.3" == report_agent.unfaithful_reason(
        "AQI 163, humidity 62, winds 4.5.", fc, [])
    assert "missing value 163" == report_agent.unfaithful_reason(
        "Temperature 9.3, humidity 62, winds 4.5.", fc, [])


def test_a_minor_value_may_be_left_out_but_a_wrong_one_may_not():
    fc = _facts_forecast()
    thin = "Light winds and damp air; AQI 163 and a temperature of 9.3 C."
    assert report_agent.unfaithful_reason(thin, fc, []) is None          # humidity and wind omitted
    assert report_agent.unfaithful_reason(thin + " Humidity near 70.", fc, [])   # 70 is not 62


def test_horizon_stale_age_and_wind_bearing_are_allowed_numbers():
    fc = _facts_forecast() | {"stale": True, "data_age_hours": 7.5}
    alerts = [{"detail": "from NW (315°)"}]
    text = ("24 hours ahead from data 7.5 hours old: AQI 163, temperature 9.3, humidity 62, "
            "winds 4.5 km/h from the northwest, 315 degrees.")
    assert report_agent.unfaithful_reason(text, fc, alerts) is None


def test_report_node_replaces_an_unfaithful_llm_report_with_the_template(monkeypatch):
    fc = _facts_forecast()
    monkeypatch.setattr(report_agent.llm, "complete",
                        lambda *a, **k: "AQI 163, temperature 29.3, humidity 62, winds 4.5.")
    out = report_agent.report_node({"forecasts": {"islamabad": fc}, "alerts": []})
    assert "29.3" not in out["reports"]["islamabad"]
    assert "9.3" in out["reports"]["islamabad"]
    assert any("rejected" in e and "29.3" in e for e in out["errors"])
