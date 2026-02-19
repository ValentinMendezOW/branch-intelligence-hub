"""Centralised configuration loaded from .env, env vars, or Streamlit secrets."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Walk up to find .env relative to this file (hub root)
_HUB_ROOT = Path(__file__).resolve().parents[3]  # branch_intelligence_hub/
load_dotenv(_HUB_ROOT / ".env")

def _read_secret(name: str, default: str = "") -> str:
    """Resolve config value from env first, then Streamlit secrets."""
    env_val = os.getenv(name)
    if env_val:
        return env_val
    try:
        import streamlit as st  # Lazy import to avoid hard dependency outside app runtime.

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


CENSUS_API_KEY: str = _read_secret("CENSUS_API_KEY", "")
BEA_API_KEY: str = _read_secret("BEA_API_KEY", "")
ORS_API_KEY: str = _read_secret("ORS_API_KEY", "")
HUD_API_KEY: str = _read_secret("HUD_API_KEY", "")
CACHE_DIR: Path = Path(os.getenv("CACHE_DIR", str(_HUB_ROOT / "data" / "cache")))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

CACHE_DIR.mkdir(parents=True, exist_ok=True)

STATE_FIPS: dict[str, str] = {
    "Alabama": "01", "Alaska": "02", "Arizona": "04", "Arkansas": "05",
    "California": "06", "Colorado": "08", "Connecticut": "09", "Delaware": "10",
    "Florida": "12", "Georgia": "13", "Hawaii": "15", "Idaho": "16",
    "Illinois": "17", "Indiana": "18", "Iowa": "19", "Kansas": "20",
    "Kentucky": "21", "Louisiana": "22", "Maine": "23", "Maryland": "24",
    "Massachusetts": "25", "Michigan": "26", "Minnesota": "27", "Mississippi": "28",
    "Missouri": "29", "Montana": "30", "Nebraska": "31", "Nevada": "32",
    "New Hampshire": "33", "New Jersey": "34", "New Mexico": "35", "New York": "36",
    "North Carolina": "37", "North Dakota": "38", "Ohio": "39", "Oklahoma": "40",
    "Oregon": "41", "Pennsylvania": "42", "Rhode Island": "44", "South Carolina": "45",
    "South Dakota": "46", "Tennessee": "47", "Texas": "48", "Utah": "49",
    "Vermont": "50", "Virginia": "51", "Washington": "53", "West Virginia": "54",
    "Wisconsin": "55", "Wyoming": "56",
}

FIPS_TO_STATE: dict[str, str] = {v: k for k, v in STATE_FIPS.items()}
