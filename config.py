
"""Central paths and environment settings for the VN-Risk AI Streamlit project."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

MARKET_CSV = DATA_DIR / "market_data.csv"
UPDATES_CSV = DATA_DIR / "updates" / "vnindex_updates.csv"

APP_TITLE = "VN-Risk AI"
TIMEZONE_NAME = "Asia/Ho_Chi_Minh"

# Load local environment variables.
# The .env file must never be committed to GitHub.
load_dotenv(ROOT_DIR / ".env", override=False)


def _get_setting(name: str) -> str:
    """Read a setting from environment variables or Streamlit Secrets."""

    # Local environment variables take priority.
    value = os.getenv(name, "").strip()
    if value:
        return value

    # Fall back to Streamlit Secrets on the cloud.
    try:
        import streamlit as st

        return str(st.secrets.get(name, "")).strip()
    except Exception:
        # Streamlit Secrets may not exist in local scripts/tests.
        return ""


CLOUDFLARE_WORKER_URL = _get_setting("CLOUDFLARE_WORKER_URL")
CLOUDFLARE_WORKER_TOKEN = _get_setting("CLOUDFLARE_WORKER_TOKEN")
