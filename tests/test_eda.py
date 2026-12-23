"""EDA helpers and the dashboard builders that draw them."""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from agentweather.analysis import eda
from agentweather.config import settings
from agentweather.dashboard import charts


def _frame(hours: int = 24 * 400, seed: int = 0, offset: float = 0.0) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    data = {"timestamp": idx}
    t = np.arange(hours)
    for metric in settings.TARGET_METRICS:
        data[metric] = np.abs(10 + offset + 5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, hours))
    data["precipitation"] = np.where(rng.random(hours) < 0.9, 0.0, rng.exponential(1.0, hours))
    return pd.DataFrame(data)


def _write_raw(folder, hours: int = 24 * 400):
    for i, city in enumerate(settings.CITIES):
        _frame(hours, seed=i, offset=3.0 * i).to_parquet(folder / f"{city}.parquet", index=False)


def test_load_city_honours_a_raw_dir_set_after_import(tmp_path, monkeypatch):
    # The default used to be bound when the module was imported, so pointing the setting at
    # another folder afterwards (as the notebook does) was silently ignored.
    _write_raw(tmp_path, hours=48)
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path)
    frame = eda.load_city("islamabad")
    assert len(frame) == 48 and str(frame.index.tz) == "UTC"
    assert len(eda.load_city("lahore", raw_dir=tmp_path)) == 48


def test_metric_stats_describe_distribution_and_persistence():
    s = eda.metric_stats(_frame()["precipitation"])
    assert 0.85 < s["zero_share"] < 0.95                     # zero-inflated
    assert s["outlier_share"] == 0.0                          # IQR is 0, so the rule says nothing
    rng = np.random.default_rng(1)
    heavy = pd.Series(np.r_[rng.normal(5, 0.5, 900), np.full(100, 30.0)])
    assert eda.metric_stats(heavy)["outlier_share"] > 0.05    # a heavy upper tail
    daily = eda.metric_stats(_frame()["temperature"])
    assert daily["autocorr_24h"] > 0.6                        # a clean daily cycle repeats
    assert eda.metric_stats(pd.Series([1.0, 2.0, np.nan, 4.0] * 50))["missing_pct"] == 25.0


def test_build_summary_covers_every_metric_and_city(tmp_path):
    _write_raw(tmp_path)
    summary = eda.build_summary(eda.load_all(tmp_path))
    assert set(summary["metrics"]) == set(settings.TARGET_METRICS)
    one = summary["metrics"]["temperature"]["islamabad"]
    assert len(one["hourly"]) == 24 and len(one["monthly"]) == 12
    assert len(one["histogram"]["counts"]) == eda.HIST_BINS
    # both cities share bin edges so their distributions overlay
    other = summary["metrics"]["temperature"]["lahore"]["histogram"]["edges"]
    assert one["histogram"]["edges"] == other
    matrix = summary["correlations"]["lahore"]["matrix"]
    assert len(matrix) == len(settings.TARGET_METRICS) and matrix[0][0] == 1.0
    json.dumps(summary)                                        # JSON-friendly


def test_findings_are_derived_from_the_numbers(tmp_path):
    _write_raw(tmp_path)
    summary = eda.build_summary(eda.load_all(tmp_path))
    text = " ".join(eda.findings(summary, "precipitation"))
    assert "zero-inflated" in text and "Islamabad" in text and "autocorrelation" in text


def test_write_summary_round_trips(tmp_path):
    _write_raw(tmp_path)
    out = tmp_path / "out" / eda.SUMMARY_FILE
    written = eda.write_summary(out, raw_dir=tmp_path)
    assert json.loads(out.read_text()) == json.loads(json.dumps(written))


def test_dashboard_eda_builders(tmp_path):
    _write_raw(tmp_path)
    summary = eda.build_summary(eda.load_all(tmp_path))
    table = charts.eda_stats_table(summary, "temperature")
    assert list(table["city"]) == ["Islamabad", "Lahore"]
    for fig in (charts.eda_histogram_figure(summary, "aqi"),
                charts.eda_profile_figure(summary, "aqi", "hourly"),
                charts.eda_profile_figure(summary, "aqi", "monthly"),
                charts.eda_correlation_figure(summary, "lahore")):
        assert isinstance(fig, go.Figure)
    assert {t.name for t in charts.eda_histogram_figure(summary, "aqi").data} == {"Islamabad", "Lahore"}
    assert charts.eda_profile_figure(summary, "aqi", "weekly") is None
    assert charts.eda_histogram_figure({}, "aqi") is None
    assert charts.eda_correlation_figure(summary, "nowhere") is None


def test_wind_direction_uses_circular_statistics():
    angles = pd.Series([350.0, 10.0] * 100)
    assert eda.circular_mean(angles) in (0.0, 360.0) or abs(eda.circular_mean(angles)) < 1e-6
    stats = eda.metric_stats(angles, circular=True)
    assert stats["mean"] < 1e-3 or stats["mean"] > 359.999        # not the arithmetic 180
    assert stats["median"] is None and stats["p95"] is None       # meaningless on a circle
    assert stats["std"] < 15                                       # a steady northerly wind
    scattered = pd.Series(np.linspace(0, 359, 360))
    assert eda.metric_stats(scattered, circular=True)["std"] > 100


def test_findings_name_the_prevailing_wind_direction(tmp_path):
    _write_raw(tmp_path, hours=24 * 60)
    summary = eda.build_summary(eda.load_all(tmp_path))
    text = " ".join(eda.findings(summary, "wind_direction"))
    assert "prevailing direction" in text and "circular spread" in text
