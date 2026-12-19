"""Deployment entrypoint for Streamlit Community Cloud.

Streamlit runs this from the repo root; it puts ``src`` on the path and starts the dashboard.
Set the main file path to ``streamlit_app.py`` when deploying.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agentweather.dashboard.app import main

main()
