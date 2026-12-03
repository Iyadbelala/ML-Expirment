"""Prediction engine for the NYC Parking Intelligence app.

Everything here is plain Python + numpy so it can be imported and tested
without Streamlit. The app in `App/app.py` is a thin layer on top.
"""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = APP_DIR / "artifacts"
