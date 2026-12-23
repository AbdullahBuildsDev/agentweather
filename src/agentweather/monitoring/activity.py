"""Summarise the agent-call and failure logs for the dashboard's Agent Activity panel.

The summary is small (one row per day, one per agent) so it travels in the snapshot while the
dashboard still shows weeks of behaviour, not only the newest log rows.
"""
from __future__ import annotations

import pandas as pd

TEMPLATE_MARK = "used template"


def _day(frame: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(frame["timestamp"], utc=True).dt.strftime("%Y-%m-%d")


def summarize(calls: pd.DataFrame | None, failures: pd.DataFrame | None,
              days: int = 14) -> dict:
    """Daily and per-agent LLM call counts, latency and template fallbacks."""
    out: dict = {"daily": [], "by_agent": []}
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    if calls is not None and not calls.empty:
        c = calls.copy()
        c["when"] = pd.to_datetime(c["timestamp"], utc=True)
        c = c[c["when"] >= cutoff]
        c["day"] = _day(c)
        c["ok"] = c["status"] == "ok"
        fallbacks = pd.Series(dtype=int)
        if failures is not None and not failures.empty:
            f = failures.copy()
            f = f[pd.to_datetime(f["timestamp"], utc=True) >= cutoff]
            f = f[f["message"].astype(str).str.contains(TEMPLATE_MARK, na=False)]
            fallbacks = f.groupby(_day(f)).size() if not f.empty else fallbacks
        for day, g in c.groupby("day"):
            out["daily"].append({
                "day": day, "calls": len(g), "ok": int(g["ok"].sum()),
                "failed": int((~g["ok"]).sum()),
                "median_latency_ms": _round(g["latency_ms"].median()),
                "template_fallbacks": int(fallbacks.get(day, 0))})
        for agent, g in c.groupby("agent"):
            out["by_agent"].append({
                "agent": agent, "calls": len(g), "ok": int(g["ok"].sum()),
                "failed": int((~g["ok"]).sum()),
                "median_latency_ms": _round(g["latency_ms"].median()),
                "p95_latency_ms": _round(g["latency_ms"].quantile(0.95))})
    return out


def _round(value) -> float | None:
    return None if pd.isna(value) else round(float(value), 0)
