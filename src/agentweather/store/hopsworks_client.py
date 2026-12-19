"""Fail-safe wrapper around the Hopsworks login.

Returns a connected project when the client is installed and the credentials in the
environment work, and None otherwise. It never raises into the pipeline: the caller
falls back to the local store, in line with the no-wrong-data policy.
"""

from __future__ import annotations

import logging
import os

from agentweather.config import settings
from agentweather.utils.env import load_env

log = logging.getLogger(__name__)


def connect():
    """Log in to Hopsworks, or return None if it is unavailable for any reason."""
    load_env()
    api_key = os.getenv("HOPSWORKS_API_KEY")
    project = os.getenv("HOPSWORKS_PROJECT")
    host = os.getenv("HOPSWORKS_HOST", settings.HOPSWORKS_DEFAULT_HOST)

    if not api_key or not project:
        log.warning("Hopsworks credentials not set; using local store")
        return None
    try:
        import hopsworks
    except ImportError:
        log.warning("hopsworks client not installed; using local store")
        return None
    try:
        return hopsworks.login(project=project, host=host, api_key_value=api_key)
    except Exception as exc:  # noqa: BLE001 - a cloud error must never break the pipeline
        log.warning("Hopsworks login failed (%s); using local store", exc)
        return None
