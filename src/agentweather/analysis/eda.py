"""Exploratory analysis of the backfilled hourly data, per metric and per city.

Pure pandas, so the same functions serve the EDA notebook and the dashboard. The loaders read
a city's local Parquet; everything else works on that frame. ``build_summary`` condenses all
of it (statistics, distribution, daily and seasonal profiles, correlations) into one small
JSON-friendly dict, which ``python -m agentweather.analysis.eda`` writes to
``reports/eda_summary.json`` so a deployed dashboard can show the EDA without the raw data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agentweather.config import settings
from agentweather.utils.compass import bearing_name

SUMMARY_FILE = "eda_summary.json"
HIST_BINS = 30


def load_city(city_key: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Load one city's hourly history with a UTC ``timestamp`` index.

    ``raw_dir`` defaults to ``settings.RAW_DIR`` read at call time, so a notebook or test that
    points the setting somewhere else is honoured.
    """
    folder = Path(raw_dir) if raw_dir is not None else settings.RAW_DIR
    frame = pd.read_parquet(folder / f"{city_key}.parquet")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.set_index("timestamp").sort_index()


def summary_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-metric count, mean, std and range."""
    return frame[settings.TARGET_METRICS].describe().T


def missing_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Missing-value count and percentage per metric."""
    missing = frame[settings.TARGET_METRICS].isna().sum()
    pct = (missing / len(frame) * 100).round(2)
    return pd.DataFrame({"missing": missing, "pct": pct})


def circular_mean(angles: pd.Series) -> float:
    """Mean direction in degrees (0-360). The mean of 350 and 10 is 0, not 180."""
    radians = np.deg2rad(angles.dropna().to_numpy(dtype="float64"))
    if radians.size == 0:
        return float("nan")
    return float(np.rad2deg(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean())) % 360)


def circular_std(angles: pd.Series) -> float:
    """Circular standard deviation in degrees (small = steady direction, large = all over)."""
    radians = np.deg2rad(angles.dropna().to_numpy(dtype="float64"))
    resultant = np.hypot(np.sin(radians).mean(), np.cos(radians).mean())
    return float(np.rad2deg(np.sqrt(-2 * np.log(max(resultant, 1e-12)))))


def _average(group: pd.Series, metric: str) -> float:
    return circular_mean(group) if metric in settings.CIRCULAR_METRICS else float(group.mean())


def hourly_profile(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Average value by hour of day (0-23, UTC); a circular mean for directions."""
    return frame.groupby(frame.index.hour)[metric].apply(_average, metric=metric)


def monthly_profile(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Average value by calendar month (1-12); a circular mean for directions."""
    return frame.groupby(frame.index.month)[metric].apply(_average, metric=metric)


def correlations(frame: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation between metrics."""
    return frame[settings.TARGET_METRICS].corr()


def metric_stats(series: pd.Series, circular: bool = False) -> dict:
    """Distribution and persistence facts for one metric of one city.

    For a circular metric (wind direction) the mean and spread are circular, and the
    order statistics that make no sense on a circle (median, percentiles, skew, outliers) are
    left empty.
    """
    values = series.dropna()
    if circular:
        # persistence of a direction: how well the unit vector 24 hours earlier predicts it
        radians = np.deg2rad(series)
        persistence = float(np.nanmean([np.sin(radians).autocorr(lag=24),
                                        np.cos(radians).autocorr(lag=24)]))
        return {
            "count": values.size, "missing_pct": round(float(series.isna().mean() * 100), 2),
            "mean": round(circular_mean(values), 3), "std": round(circular_std(values), 3),
            "min": round(float(values.min()), 3), "p05": None, "median": None, "p95": None,
            "max": round(float(values.max()), 3), "skew": None,
            "zero_share": round(float((values == 0).mean()), 4), "outlier_share": None,
            "autocorr_24h": round(persistence, 3),
        }
    q1, q3 = values.quantile([0.25, 0.75])
    spread = q3 - q1
    outside = (values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)
    return {
        "count": values.size,
        "missing_pct": round(float(series.isna().mean() * 100), 2),
        "mean": round(float(values.mean()), 3),
        "std": round(float(values.std()), 3),
        "min": round(float(values.min()), 3),
        "p05": round(float(values.quantile(0.05)), 3),
        "median": round(float(values.median()), 3),
        "p95": round(float(values.quantile(0.95)), 3),
        "max": round(float(values.max()), 3),
        "skew": round(float(values.skew()), 3),
        "zero_share": round(float((values == 0).mean()), 4),
        "outlier_share": round(float(outside.mean()), 4) if spread > 0 else 0.0,
        # How much of the value 24 hours ahead the value now already explains: the ceiling
        # a naive persistence forecast works against.
        "autocorr_24h": round(float(series.autocorr(lag=24)), 3),
    }


def histogram(series: pd.Series, bins: int = HIST_BINS,
              value_range: tuple[float, float] | None = None) -> dict:
    """Counts per bin over ``value_range`` (shared across cities so they overlay)."""
    values = series.dropna().to_numpy()
    counts, edges = np.histogram(values, bins=bins, range=value_range)
    return {"edges": [round(float(e), 4) for e in edges], "counts": [int(c) for c in counts]}


def build_summary(frames: dict[str, pd.DataFrame]) -> dict:
    """All EDA facts for every city and metric in one JSON-friendly dict."""
    summary: dict = {"metrics": {}, "correlations": {}, "period": {}}
    for city, frame in frames.items():
        summary["period"][city] = {
            "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat(),
            "rows": len(frame)}
        summary["correlations"][city] = {
            "metrics": settings.TARGET_METRICS,
            "matrix": correlations(frame).round(3).fillna(0).to_numpy().tolist()}
    for metric in settings.TARGET_METRICS:
        pooled = pd.concat([f[metric] for f in frames.values()]).dropna()
        value_range = (float(pooled.min()), float(pooled.max())) if len(pooled) else None
        per_city = {}
        for city, frame in frames.items():
            per_city[city] = {
                "stats": metric_stats(frame[metric], metric in settings.CIRCULAR_METRICS),
                "histogram": histogram(frame[metric], value_range=value_range),
                "hourly": hourly_profile(frame, metric).round(3).reindex(range(24)).tolist(),
                "monthly": monthly_profile(frame, metric).round(3).reindex(range(1, 13)).tolist(),
            }
        summary["metrics"][metric] = per_city
    return summary


_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def findings(summary: dict, metric: str) -> list[str]:
    """Plain-language observations for a metric, each derived from the numbers."""
    per_city = summary["metrics"][metric]
    label = metric.replace("_", " ")
    unit = settings.METRIC_UNITS.get(metric, "")
    out = []
    means = {c: d["stats"]["mean"] for c, d in per_city.items()}
    out.append(f"Mean {label}: " + ", ".join(
        f"{settings.CITIES[c].name} {m:g}{unit}" for c, m in means.items()) + ".")
    for city, d in per_city.items():
        name, s = settings.CITIES[city].name, d["stats"]
        monthly = pd.Series(d["monthly"], index=_MONTHS)
        hourly = pd.Series(d["hourly"])
        if metric in settings.CIRCULAR_METRICS:
            out.append(f"{name}: prevailing direction {bearing_name(s['mean'])} "
                       f"({s['mean']:g}°), circular spread {s['std']:g}° "
                       "(near 0 would mean a steady wind, near 100 or more means no steady direction).")
        elif monthly.notna().any():
            out.append(f"{name}: highest in {monthly.idxmax()} ({monthly.max():g}{unit}), "
                       f"lowest in {monthly.idxmin()} ({monthly.min():g}{unit}); "
                       f"daily peak at {int(hourly.idxmax()):02d}:00 UTC.")
        if s["zero_share"] > 0.3 and metric not in settings.CIRCULAR_METRICS:
            out.append(f"{name}: {s['zero_share']:.0%} of hours are exactly zero, so the "
                       "series is zero-inflated and hard for a squared-error model.")
        strength = ("strong" if s["autocorr_24h"] >= 0.7 else
                    "moderate" if s["autocorr_24h"] >= 0.4 else "weak")
        out.append(f"{name}: the value 24 hours earlier is a {strength} guide "
                   f"(autocorrelation {s['autocorr_24h']:.2f}), which sets the bar a model "
                   "has to beat.")
        if s["missing_pct"] > 1:
            out.append(f"{name}: {s['missing_pct']:.1f}% of {label} values are missing.")
        if s["outlier_share"] and s["outlier_share"] > 0.05:
            out.append(f"{name}: {s['outlier_share']:.1%} of values lie beyond 1.5 IQR, a "
                       "heavy upper tail.")
    return out


def load_all(raw_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    return {city: load_city(city, raw_dir) for city in settings.CITIES}


def write_summary(path: Path, raw_dir: Path | None = None) -> dict:
    summary = build_summary(load_all(raw_dir))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, separators=(",", ":")) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the EDA summary the dashboard reads.")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=settings.REPORTS_DIR / SUMMARY_FILE)
    args = parser.parse_args()
    summary = write_summary(args.out, args.raw_dir)
    print(f"wrote {args.out} ({len(summary['metrics'])} metrics, "
          f"{sum(p['rows'] for p in summary['period'].values())} rows)")


if __name__ == "__main__":
    main()
