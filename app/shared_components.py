"""Shared UI components and data-loading logic for the Streamlit Hub."""

import sys
from pathlib import Path

# Ensure src/ is on the path so branch_hub is importable
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st
import pandas as pd
import numpy as np
import logging
import datetime
from typing import Optional

from branch_hub.utils.config import (
    CENSUS_API_KEY, BEA_API_KEY, ORS_API_KEY,
    STATE_FIPS, CACHE_DIR,
)
from branch_hub.collectors.fdic import FDICCollector, FDICSODCollector, apply_sod_filters
from branch_hub.collectors.census import CensusCollector, add_lmi_indicators
from branch_hub.collectors.bea import BEACollector
from branch_hub.collectors.zillow import ZillowCollector

logger = logging.getLogger(__name__)

HIST_SOD_MIN_YEAR = 1994
HIST_SOD_MAX_YEAR = 2024

# ---- CSS ----
HUB_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Source+Sans+3:wght@400;600;700&display=swap');

:root{
  --hub-ink:#0f2740;
  --hub-muted:#4b6178;
  --hub-accent:#0f6c8d;
  --hub-panel:#ffffffcc;
  --hub-border:#dbe5ef;
}

.stApp{
  background:
    radial-gradient(1100px 520px at 12% -8%, #d4ebff 0%, transparent 60%),
    radial-gradient(1100px 520px at 88% -18%, #d8f3ec 0%, transparent 58%),
    linear-gradient(180deg, #f8fbff 0%, #f3f8ff 100%);
}

html, body, [data-testid="stAppViewContainer"]{
  font-family: "Source Sans 3", sans-serif;
  color: var(--hub-ink);
}

.main .block-container{
  padding-top: 5.1rem;
}

.main-header{
  font-family: "Space Grotesk", sans-serif;
  font-size:2.2rem;
  font-weight:700;
  letter-spacing:-0.02em;
  color:var(--hub-ink);
  margin-bottom:.35rem;
}

.sub-header{
  font-family: "Space Grotesk", sans-serif;
  font-size:1.3rem;
  color:var(--hub-accent);
  margin-top:1.25rem;
}

.insight-box{
  background:var(--hub-panel);
  border:1px solid var(--hub-border);
  border-left:4px solid var(--hub-accent);
  padding:1rem;
  border-radius:10px;
  margin:.75rem 0;
  color:var(--hub-ink);
}

.reload-banner{
  background:#fff7d7;
  border:1px solid #ffd24d;
  padding:.65rem .9rem;
  border-radius:8px;
  margin:.5rem 0;
  font-size:.9rem;
}

[data-testid="stSidebar"]{
  background:linear-gradient(180deg, #f4f8ff 0%, #edf6ff 100%);
  border-right:1px solid var(--hub-border);
}

/* Group separators in default multipage navigation:
   Hub | Strategy Models | Performance/Spatial | National/Executive */
[data-testid="stSidebarNav"] ul li:nth-child(1),
[data-testid="stSidebarNav"] ul li:nth-child(5),
[data-testid="stSidebarNav"] ul li:nth-child(10){
  border-bottom:1px solid #b8c8db;
  margin-bottom:.4rem;
  padding-bottom:.4rem;
}

[data-testid="stHeader"]{
  background:#0b2f57;
  border-bottom:1px solid #1a4a7a;
  min-height:72px;
}

[data-testid="stHeader"]::before{
  content:"Branch Intelligence Hub";
  position:absolute;
  left:1.1rem;
  top:.34rem;
  font-family:"Space Grotesk", sans-serif;
  font-size:1.35rem;
  font-weight:700;
  color:#ffffff;
  letter-spacing:-0.01em;
}

[data-testid="stHeader"]::after{
  content:"Integrated branch network strategy: site selection, optimisation, forecasting & performance analysis";
  position:absolute;
  left:1.1rem;
  top:2.22rem;
  font-family:"Source Sans 3", sans-serif;
  font-size:.86rem;
  font-weight:600;
  color:#d5e7ff;
  line-height:1.2;
  width:min(72vw, 980px);
  white-space:normal;
}

[data-testid="stToolbar"], [data-testid="stDecoration"]{
  z-index:1001;
}

[data-testid="stToolbar"] *{
  color:#f0f6ff !important;
}

[data-testid="stMetric"]{
  background:var(--hub-panel);
  border:1px solid var(--hub-border);
  border-radius:10px;
  padding:.45rem .7rem;
}

[data-testid="stExpander"]{
  border:1px solid var(--hub-border);
  border-radius:10px;
  background:#fbfdff;
}

.stDataFrame{
  border-radius:10px;
  overflow:hidden;
}
</style>
"""


def _init_sidebar_defaults():
    """Set sidebar defaults in session_state on first run only."""
    defaults = {
        "sb_state": "New Jersey",
        "sb_target_bank": "JPMorgan Chase Bank",
        "sb_as_of": datetime.date.today() - datetime.timedelta(days=730),
        "sb_ta_radius": 3.0,
        "sb_min_distance": 1.0,
        "sb_top_n": 20,
        "sb_census_key": CENSUS_API_KEY,
        "sb_bea_key": BEA_API_KEY,
        "sb_load_historical": False,
        "sb_hist_start_year": 2020,
        "sb_hist_end_year": 2024,
    }
    # If data has already been loaded in this session, keep sidebar defaults aligned.
    loaded_cfg = st.session_state.get("hub_cfg", {})
    if loaded_cfg:
        defaults["sb_state"] = loaded_cfg.get("state", defaults["sb_state"])
        defaults["sb_target_bank"] = loaded_cfg.get("target_bank", defaults["sb_target_bank"])
        defaults["sb_hist_start_year"] = loaded_cfg.get("hist_start_year", defaults["sb_hist_start_year"])
        defaults["sb_hist_end_year"] = loaded_cfg.get("hist_end_year", defaults["sb_hist_end_year"])

    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


def setup_page(title: str = "Branch Intelligence Hub"):
    st.set_page_config(page_title=title, page_icon="🏦", layout="wide")
    st.markdown(HUB_CSS, unsafe_allow_html=True)


def render_sidebar() -> dict:
    """Render the unified sidebar. Returns dict of config values.

    All widget values are persisted via session_state keys so they
    survive page navigation. After data is loaded, the bank selector
    becomes a searchable dropdown populated from branch data.
    """
    _init_sidebar_defaults()

    st.sidebar.image("https://img.icons8.com/color/96/bank-building.png", width=60)
    st.sidebar.title("Branch Intelligence Hub")

    # ── State selection ──────────────────────────────────────────────
    state_list = list(STATE_FIPS.keys())
    selected_state = st.sidebar.selectbox("State", state_list, key="sb_state")
    state_fips = STATE_FIPS[selected_state]

    # ── Target bank ──────────────────────────────────────────────────
    available_banks = _get_available_banks_for_state(selected_state)
    if available_banks:
        st.sidebar.caption(f"{len(available_banks)} banks available in selected state")

        current_val = st.session_state.get("sb_target_bank", "")
        if current_val not in available_banks:
            matches = [b for b in available_banks if current_val.lower() in b.lower()]
            st.session_state["sb_target_bank"] = matches[0] if matches else available_banks[0]

        current_val = st.session_state.get("sb_target_bank", available_banks[0])
        if current_val not in available_banks:
            st.session_state["sb_target_bank"] = available_banks[0]
            current_val = available_banks[0]

        target_bank = st.sidebar.selectbox(
            "Target Bank",
            available_banks,
            index=available_banks.index(current_val),
            key="sb_target_bank",
            help="Only banks with branches in the selected state are listed.",
        )
    else:
        target_bank = st.sidebar.text_input(
            "Target Bank",
            key="sb_target_bank",
            help="No bank list available yet; enter a bank name manually.",
        )

    # ── As-of date ───────────────────────────────────────────────────
    as_of = st.sidebar.date_input("As-of Date (backtest)", key="sb_as_of")

    # ── Constraints ──────────────────────────────────────────────────
    with st.sidebar.expander("Model Constraints"):
        ta_radius = st.slider("Trade-area radius (miles)", 1.0, 10.0, step=0.5, key="sb_ta_radius")
        min_distance = st.slider("Min distance from own branch (mi)", 0.5, 5.0, step=0.5, key="sb_min_distance")
        top_n = st.slider("Top-N candidates", 5, 50, step=5, key="sb_top_n")

    # ── API keys ─────────────────────────────────────────────────────
    with st.sidebar.expander("API Keys"):
        census_key = st.text_input("Census API Key", type="password", key="sb_census_key")
        bea_key = st.text_input("BEA API Key", type="password", key="sb_bea_key")

    # ── Historical SOD ───────────────────────────────────────────────
    load_historical = st.sidebar.checkbox(
        "Load historical SOD",
        help=f"Loads a configurable year range of SOD data ({HIST_SOD_MIN_YEAR}-{HIST_SOD_MAX_YEAR}) for cohort and panel analysis.",
        key="sb_load_historical",
    )
    hist_start_year = int(st.session_state.get("sb_hist_start_year", 2020))
    hist_end_year = int(st.session_state.get("sb_hist_end_year", 2024))
    if hist_start_year > hist_end_year:
        hist_start_year, hist_end_year = hist_end_year, hist_start_year

    if load_historical:
        hist_start_year, hist_end_year = st.sidebar.slider(
            "Historical SOD year range",
            min_value=HIST_SOD_MIN_YEAR,
            max_value=HIST_SOD_MAX_YEAR,
            value=(hist_start_year, hist_end_year),
            step=1,
            help="Select start and end year (inclusive).",
        )
        st.session_state["sb_hist_start_year"] = int(hist_start_year)
        st.session_state["sb_hist_end_year"] = int(hist_end_year)
        st.sidebar.caption(f"Selected range: {hist_start_year}-{hist_end_year}")

    # ── Detect config changes → prompt reload ────────────────────────
    if "hub_cfg" in st.session_state:
        old = st.session_state["hub_cfg"]
        changed = []
        if old.get("state") != selected_state:
            changed.append("State")
        if old.get("target_bank") != target_bank:
            changed.append("Target Bank")
        if old.get("load_historical", False) != load_historical:
            changed.append("Historical SOD")
        if load_historical:
            if old.get("hist_start_year") != int(hist_start_year) or old.get("hist_end_year") != int(hist_end_year):
                changed.append("Historical Year Range")
        if changed:
            st.sidebar.markdown(
                f'<div class="reload-banner">Settings changed: <b>{", ".join(changed)}</b>. '
                f'Click <b>Load Data</b> to apply.</div>',
                unsafe_allow_html=True,
            )

    # ── Load button ──────────────────────────────────────────────────
    load_btn = st.sidebar.button("Load Data", type="primary", use_container_width=True)

    return {
        "state": selected_state,
        "state_fips": state_fips,
        "target_bank": target_bank,
        "as_of_date": as_of,
        "ta_radius": ta_radius,
        "min_distance": min_distance,
        "top_n": top_n,
        "census_key": census_key,
        "bea_key": bea_key,
        "load_historical": load_historical,
        "hist_start_year": int(st.session_state.get("sb_hist_start_year", 2020)),
        "hist_end_year": int(st.session_state.get("sb_hist_end_year", 2024)),
        "load_clicked": load_btn,
    }


@st.cache_data(ttl=3600, show_spinner="Loading FDIC branches...")
def load_branches(state_name: str) -> pd.DataFrame:
    return FDICCollector().get_state_branches(state_name)


@st.cache_data(ttl=3600, show_spinner="Loading FDIC deposits (SOD)...")
def load_sod(state_name: str, year: int = 2024) -> pd.DataFrame:
    return FDICSODCollector().get_state_sod(state_name, year)


@st.cache_data(ttl=3600, show_spinner="Loading multi-year SOD...")
def load_multi_year_sod(state_name: str, start_year: int = 2020, end_year: int = 2024) -> pd.DataFrame:
    start_year = int(start_year)
    end_year = int(end_year)
    if start_year > end_year:
        start_year, end_year = end_year, start_year
    years = list(range(end_year, start_year - 1, -1))
    return FDICSODCollector().get_multi_year_sod(state_name, years=years)


@st.cache_data(ttl=21_600, show_spinner="Loading national FDIC branches...")
def load_national_branches() -> pd.DataFrame:
    return FDICCollector().get_all_branches()


@st.cache_data(ttl=21_600, show_spinner="Loading national FDIC SOD...")
def load_national_sod(year: int = 2024) -> pd.DataFrame:
    return FDICSODCollector().get_all_sod(year=year)


@st.cache_data(ttl=7200, show_spinner="Loading Census demographics...")
def load_demographics(state_fips: str, api_key: str) -> pd.DataFrame:
    # Census ACS can be queried without an API key (lower quota),
    # so keep this available by default and use key only when provided.
    effective_key = (api_key or CENSUS_API_KEY or "").strip()
    return CensusCollector(effective_key).get_county_demographics(state_fips)


@st.cache_data(ttl=7200, show_spinner="Loading BEA GDP...")
def load_gdp(state_fips: str, api_key: str) -> pd.DataFrame:
    if not api_key:
        return pd.DataFrame()
    return BEACollector(api_key).get_county_gdp(state_fips)


@st.cache_data(ttl=7200, show_spinner="Loading Zillow home values...")
def load_zhvi(state_abbr: str) -> pd.DataFrame:
    if not state_abbr:
        return pd.DataFrame()
    return ZillowCollector().get_county_zhvi(state_abbr)


def load_all_data(cfg: dict) -> dict:
    """Load all data sources and store in session state."""
    branches = load_branches(cfg["state"])
    sod = load_sod(cfg["state"])
    sod_filtered = apply_sod_filters(sod) if not sod.empty else sod
    demographics = load_demographics(cfg["state_fips"], cfg["census_key"])
    if not demographics.empty:
        demographics = add_lmi_indicators(demographics)
    gdp = load_gdp(cfg["state_fips"], cfg["bea_key"])

    # Zillow home values
    state_abbr = branches["state_abbr"].iloc[0] if "state_abbr" in branches.columns and not branches.empty else None
    zhvi = load_zhvi(state_abbr) if state_abbr else pd.DataFrame()

    # Merge SOD deposits into branches via cert + spatial proximity
    # (FDIC Locations uses OFFNUM while SOD uses UNINUMBR — different ID systems)
    if not sod.empty and not branches.empty:
        from branch_hub.geo.distance import haversine_vectorized
        branches["deposits"] = np.nan
        branches["deposits_millions"] = np.nan
        for cert in set(branches["cert"].astype(str)) & set(sod["cert"].astype(str)):
            b_mask = branches["cert"].astype(str) == cert
            s_sub = sod[sod["cert"].astype(str) == cert].dropna(subset=["latitude", "longitude"])
            if s_sub.empty:
                continue
            for idx in branches[b_mask].index:
                if pd.isna(branches.at[idx, "latitude"]) or pd.isna(branches.at[idx, "longitude"]):
                    continue
                dists = haversine_vectorized(
                    branches.at[idx, "latitude"], branches.at[idx, "longitude"],
                    s_sub["latitude"].values, s_sub["longitude"].values,
                )
                best = int(np.argmin(dists))
                if dists[best] < 0.3:  # within 0.3 miles
                    branches.at[idx, "deposits"] = s_sub.iloc[best]["deposits"]
                    branches.at[idx, "deposits_millions"] = s_sub.iloc[best]["deposits_millions"]

    if "deposits" not in branches.columns:
        branches["deposits"] = np.nan

    # Multi-year SOD for historical panel & cohort trends
    multi_year_sod = pd.DataFrame()
    if cfg.get("load_historical"):
        multi_year_sod = load_multi_year_sod(
            cfg["state"],
            start_year=cfg.get("hist_start_year", 2020),
            end_year=cfg.get("hist_end_year", 2024),
        )

    data = {
        "branches": branches,
        "sod": sod,
        "sod_filtered": sod_filtered,
        "multi_year_sod": multi_year_sod,
        "demographics": demographics,
        "gdp": gdp,
        "zhvi": zhvi,
        "state": cfg["state"],
        "target_bank": cfg["target_bank"],
    }
    st.session_state["hub_data"] = data
    st.session_state["hub_cfg"] = cfg
    return data


def load_all_national_data(year: int = 2024) -> dict:
    """Load national-level FDIC datasets and store in session state."""
    branches = load_national_branches()
    sod = load_national_sod(year=year)
    sod_filtered = apply_sod_filters(sod) if not sod.empty else sod

    data = {
        "branches": branches,
        "sod": sod,
        "sod_filtered": sod_filtered,
        "year": year,
        "loaded_at": datetime.datetime.utcnow(),
    }
    st.session_state["national_data"] = data
    st.session_state["national_cfg"] = {"year": year}
    return data


def get_data() -> dict:
    """Retrieve loaded data from session state."""
    return st.session_state.get("hub_data", {})


def get_cfg() -> dict:
    return st.session_state.get("hub_cfg", {})


def get_national_data() -> dict:
    return st.session_state.get("national_data", {})


def _get_available_banks_for_state(state_name: str) -> list[str]:
    """Get unique bank names for a state using loaded data or cached branch fetch."""
    hub_data = st.session_state.get("hub_data")
    if hub_data and hub_data.get("state") == state_name:
        branches_df = hub_data.get("branches", pd.DataFrame())
    else:
        try:
            branches_df = load_branches(state_name)
        except Exception as exc:
            logger.warning("Failed to load branches for bank selector: %s", exc)
            branches_df = pd.DataFrame()

    if branches_df.empty or "institution_name" not in branches_df.columns:
        return []

    banks = (
        branches_df["institution_name"]
        .dropna()
        .astype(str)
        .str.strip()
    )
    banks = sorted([b for b in banks.unique().tolist() if b])
    return banks


def render_analysis_help(
    section_title: str,
    what_is_shown: str,
    how_to_read: Optional[list[str]] = None,
    limits: Optional[list[str]] = None,
):
    """Reusable collapsible explainer for analysis sections."""
    with st.expander(f"What this shows: {section_title}", expanded=False):
        st.markdown(what_is_shown)
        if how_to_read:
            st.markdown("**How to read it**")
            st.markdown("\n".join(f"- {line}" for line in how_to_read))
        if limits:
            st.markdown("**Limits / assumptions**")
            st.markdown("\n".join(f"- {line}" for line in limits))


def require_data():
    """Render sidebar globally and guard page if state data not loaded."""
    cfg = render_sidebar()
    if cfg.get("load_clicked"):
        with st.spinner(f"Loading data for {cfg['state']}..."):
            data = load_all_data(cfg)
        st.sidebar.success(f"Loaded {len(data['branches']):,} branches")
    if "hub_data" not in st.session_state:
        st.info("Use the sidebar to select a state and click **Load Data** to begin.")
        st.stop()
    # Backfill demographics when older session payloads are missing it.
    hub_data = st.session_state.get("hub_data", {})
    if isinstance(hub_data, dict) and hub_data.get("demographics", pd.DataFrame()).empty:
        cfg_loaded = st.session_state.get("hub_cfg", cfg)
        state_name = cfg_loaded.get("state", cfg.get("state"))
        state_fips = cfg_loaded.get("state_fips") or STATE_FIPS.get(state_name, "")
        if state_fips:
            demo = load_demographics(state_fips, cfg_loaded.get("census_key", cfg.get("census_key", "")))
            if not demo.empty:
                hub_data["demographics"] = add_lmi_indicators(demo)
                st.session_state["hub_data"] = hub_data


def export_button(df: pd.DataFrame, filename: str = "export.csv", label: str = "Export CSV"):
    """Render a CSV download button."""
    csv = df.to_csv(index=False)
    st.download_button(label, csv, filename, "text/csv")
