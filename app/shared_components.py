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
from branch_hub.collectors.releases import get_release
from branch_hub.utils.data_notes import source_notes

logger = logging.getLogger(__name__)

HIST_SOD_MIN_YEAR = 1994

from ui_theme import HUB_CSS, configure_charts


@st.cache_data(ttl=3600, show_spinner=False)
def available_release(source: str) -> dict:
    return get_release(source)


def available_sod_years() -> list[int]:
    return list(range(int(available_release("fdic")["year"]), HIST_SOD_MIN_YEAR - 1, -1))


def _init_sidebar_defaults():
    """Set sidebar defaults in session_state on first run only."""
    defaults = {
        "sb_state": "New Jersey",
        "sb_target_bank": "JPMorgan Chase Bank",
        "sb_ta_radius": 3.0,
        "sb_min_distance": 1.0,
        "sb_top_n": 20,
        "sb_census_key": CENSUS_API_KEY,
        "sb_bea_key": BEA_API_KEY,
        "sb_load_historical": False,
        "sb_hist_start_year": 2020,
        "sb_hist_end_year": int(available_release("fdic")["year"]),
        "sb_snapshot_year": None,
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
    configure_charts()


def render_sidebar() -> dict:
    """Render the unified sidebar. Returns dict of config values.

    All widget values are persisted via session_state keys so they
    survive page navigation. After data is loaded, the bank selector
    becomes a searchable dropdown populated from branch data.
    """
    _init_sidebar_defaults()

    st.sidebar.markdown(
        '<div class="sidebar-brand"><span>Network strategy</span>'
        '<strong>Branch Intelligence Hub</strong></div>', unsafe_allow_html=True,
    )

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
            key="sb_target_bank",
            help="Only banks with branches in the selected state are listed.",
        )
    else:
        target_bank = st.sidebar.text_input(
            "Target Bank",
            key="sb_target_bank",
            help="No bank list available yet; enter a bank name manually.",
        )

    # ── Constraints ──────────────────────────────────────────────────
    with st.sidebar.expander("Model Constraints"):
        ta_radius = st.slider("Trade-area radius (miles)", 1.0, 10.0, step=0.5, key="sb_ta_radius")
        min_distance = st.slider("Min distance from own branch (mi)", 0.5, 5.0, step=0.5, key="sb_min_distance")
        top_n = st.slider("Top-N candidates", 5, 50, step=5, key="sb_top_n")

    # ── API keys ─────────────────────────────────────────────────────
    with st.sidebar.expander("API Keys"):
        st.caption("Deployment credentials apply to all visitors. Override here only if needed.")
        census_key = st.text_input("Census API Key", type="password", key="sb_census_key")
        bea_key = st.text_input("BEA API Key", type="password", key="sb_bea_key")

    years = available_sod_years()
    latest_year = years[0]
    release_label = "Latest available" if available_release("fdic")["verified"] else "Last known release (check unavailable)"
    with st.sidebar.expander("Data period", expanded=False):
        snapshot_year = st.selectbox(
            "Deposit snapshot", [None] + years, key="sb_snapshot_year",
            format_func=lambda year: f"{release_label} ({latest_year})" if year is None else str(year),
            help="Controls the deposit snapshot. Historical analysis below uses its own year range.",
        )
        st.caption("Demographics and economic context use their latest published releases. Optional backtesting is configured on the Greenfield Openings page, not here.")

    # ── Historical SOD ───────────────────────────────────────────────
    load_historical = st.sidebar.checkbox(
        "Load historical SOD",
        help=f"Loads a configurable year range of SOD data ({HIST_SOD_MIN_YEAR}-{latest_year}) for cohort and panel analysis.",
        key="sb_load_historical",
    )
    hist_start_year = int(st.session_state.get("sb_hist_start_year", 2020))
    hist_end_year = int(st.session_state.get("sb_hist_end_year", latest_year))
    hist_start_year = max(HIST_SOD_MIN_YEAR, min(hist_start_year, latest_year))
    hist_end_year = max(HIST_SOD_MIN_YEAR, min(hist_end_year, latest_year))
    if hist_start_year > hist_end_year:
        hist_start_year, hist_end_year = hist_end_year, hist_start_year

    if load_historical:
        hist_start_year, hist_end_year = st.sidebar.slider(
            "Historical SOD year range",
            min_value=HIST_SOD_MIN_YEAR,
            max_value=latest_year,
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
        if old.get("snapshot_year") != snapshot_year:
            changed.append("Deposit snapshot")
        if old.get("census_key") != census_key or old.get("bea_key") != bea_key:
            changed.append("API credentials")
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
        "ta_radius": ta_radius,
        "min_distance": min_distance,
        "top_n": top_n,
        "census_key": census_key,
        "bea_key": bea_key,
        "snapshot_year": snapshot_year,
        "load_historical": load_historical,
        "hist_start_year": int(st.session_state.get("sb_hist_start_year", 2020)),
        "hist_end_year": int(st.session_state.get("sb_hist_end_year", latest_year)),
        "load_clicked": load_btn,
    }


@st.cache_data(ttl=3600, show_spinner="Loading FDIC branches...")
def load_branches(state_name: str) -> pd.DataFrame:
    return FDICCollector().get_state_branches(state_name)


@st.cache_data(ttl=3600, show_spinner="Loading FDIC deposits (SOD)...")
def load_sod(state_name: str, year: Optional[int] = None) -> pd.DataFrame:
    return FDICSODCollector().get_state_sod(state_name, year)


@st.cache_data(ttl=3600, show_spinner="Loading multi-year SOD...")
def load_multi_year_sod(state_name: str, start_year: int = 2020, end_year: Optional[int] = None) -> pd.DataFrame:
    start_year = int(start_year)
    end_year = int(end_year) if end_year is not None else int(available_release("fdic")["year"])
    if start_year > end_year:
        start_year, end_year = end_year, start_year
    years = list(range(end_year, start_year - 1, -1))
    return FDICSODCollector().get_multi_year_sod(state_name, years=years)


@st.cache_data(ttl=21_600, show_spinner="Loading national FDIC branches...")
def load_national_branches() -> pd.DataFrame:
    return FDICCollector().get_all_branches()


@st.cache_data(ttl=21_600, show_spinner="Loading national FDIC SOD...")
def load_national_sod(year: Optional[int] = None) -> pd.DataFrame:
    return FDICSODCollector().get_all_sod(year=year)


@st.cache_data(ttl=7200, show_spinner="Loading Census demographics...")
def load_demographics(state_fips: str, api_key: str, year: Optional[int] = None) -> pd.DataFrame:
    # Census ACS can be queried without an API key (lower quota),
    # so keep this available by default and use key only when provided.
    effective_key = (api_key or CENSUS_API_KEY or "").strip()
    return CensusCollector(effective_key).get_county_demographics(state_fips, year=year)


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
    releases = {name: available_release(name) for name in ["fdic", "census"]}
    sod_year = cfg.get("snapshot_year") or int(releases["fdic"]["year"])
    sod = load_sod(cfg["state"], year=sod_year)
    sod_filtered = apply_sod_filters(sod) if not sod.empty else sod
    demographics = load_demographics(cfg["state_fips"], cfg["census_key"], year=int(releases["census"]["year"]))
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
            end_year=cfg.get("hist_end_year", sod_year),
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
        "releases": releases,
        "sod_year": sod_year,
        "history_requested": bool(cfg.get("load_historical")),
    }
    st.session_state["hub_data"] = data
    st.session_state["hub_cfg"] = cfg
    return data


def load_all_national_data(year: Optional[int] = None) -> dict:
    """Load national-level FDIC datasets and store in session state."""
    branches = load_national_branches()
    release = available_release("fdic")
    year = int(year) if year is not None else int(release["year"])
    sod = load_national_sod(year=year)
    sod_filtered = apply_sod_filters(sod) if not sod.empty else sod

    data = {
        "branches": branches,
        "sod": sod,
        "sod_filtered": sod_filtered,
        "year": year,
        "releases": {"fdic": release},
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
    render_data_notes()


def render_data_notes():
    """Small, closed-by-default source footnote shared across pages."""
    with st.sidebar.expander("Data sources & freshness", expanded=False):
        st.caption("Reporting periods describe the observations; retrieval dates describe when this app fetched them.")
        for key, title in [("hub_data", "State analysis"), ("national_data", "National analysis")]:
            data = st.session_state.get(key, {})
            if data:
                st.markdown(f"**{title}**")
                for row in source_notes(data).to_dict("records"):
                    st.markdown(f"**{row['Source']}**  \n{row['Reporting period']}")
                    st.caption(f"{row['Variables']} | Retrieved: {row['Retrieved (UTC)']} UTC | {row['Status']}")
                historical = data.get("multi_year_sod", pd.DataFrame())
                if key == "hub_data" and st.session_state.get("hub_cfg", {}).get("load_historical"):
                    cfg = st.session_state["hub_cfg"]
                    requested = set(range(int(cfg["hist_start_year"]), int(cfg["hist_end_year"]) + 1))
                    loaded = set(pd.to_numeric(historical.get("year", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
                    missing = sorted(requested - loaded)
                    if missing:
                        st.caption("Historical years unavailable: " + ", ".join(map(str, missing)))
                sod = data.get("sod", pd.DataFrame())
                demo = data.get("demographics", pd.DataFrame())
                if not sod.empty and not demo.empty and "county" in sod and "NAME" in demo:
                    from branch_hub.features.feature_builder import clean_county_name
                    unmatched = set(sod["county"].dropna().map(clean_county_name)) - set(demo["NAME"].dropna().map(clean_county_name))
                    if unmatched:
                        st.caption("Geography note: no matching ACS county in this release for " + ", ".join(sorted(unmatched)) + ". These areas are excluded from per-capita comparisons, not treated as zero population.")
        if not st.session_state.get("hub_data") and not st.session_state.get("national_data"):
            st.caption("Load data to see actual reporting periods and retrieval dates.")
        st.markdown(
            "**Refresh policy:** Published releases and API responses are checked daily when loading data; "
            "in-memory results may persist for up to two further hours (six for national loads). "
            "Use Load Data to apply updates to the current session. Failed requests can use a clearly marked older cached response."
        )
        st.caption(
            "Latest context and historical panels are separate: choosing an older deposit year does not rewind the "
            "current branch register, Census or GDP. Temporal De Novo models use their selected feature year."
        )
        from branch_hub.collectors.tract_demographics import DEFAULT_TRACT_DEMO_PATH
        st.markdown("**Local tract population & household income:** " + (
            "2016-2026 historical/estimate series; 2031 projection. Supplied February 2026; not refreshed by API keys. "
            "Used in temporal models and MSA context; model-selected year applies."
            if DEFAULT_TRACT_DEMO_PATH.exists() else "Local file unavailable."
        ))
        st.markdown("**Drive times (OpenRouteService):** " + (
            "Key configured. Routing is requested on demand; network vintage is not supplied by the response. "
            "Circular fallback is identified in the catchment analysis."
            if ORS_API_KEY else "Key not configured. Circular fallback is available."
        ))
        st.caption("API keys authorize requests; they do not determine reporting years.")


def export_button(df: pd.DataFrame, filename: str = "export.csv", label: str = "Export CSV"):
    """Render a CSV download button."""
    csv = df.to_csv(index=False)
    st.download_button(label, csv, filename, "text/csv")
