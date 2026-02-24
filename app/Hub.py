"""Branch Intelligence Hub - Main entry point.

Run: streamlit run app/Hub.py
"""

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
_SRC = _APP_DIR.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import streamlit as st
from shared_components import setup_page, render_sidebar, load_all_data, HUB_CSS

setup_page()

st.markdown('<p class="main-header">Overview</p>', unsafe_allow_html=True)
st.markdown("**State-level snapshot and quick access to all analysis modules**")

cfg = render_sidebar()

if cfg["load_clicked"]:
    with st.spinner(f"Loading data for {cfg['state']}..."):
        data = load_all_data(cfg)
    st.sidebar.success(f"Loaded {len(data['branches']):,} branches")
    st.session_state["hub_show_overview"] = False


def _render_hub_overview_text():
    st.markdown("---")
    st.markdown("""
### Getting Started

1. Select a **State** and enter the **Target Bank** name in the sidebar.
2. Click **Load Data** (first load fetches from FDIC + Census; subsequent loads use local cache).
3. Navigate to the pages in the sidebar to explore all analysis modules.

### Capabilities

| Page | What It Does |
|------|-------------|
| **Market Overview** | State-level metrics, county rankings, competitive landscape, LMI/CRA |
| **Greenfield Openings** | Recommend top-N new branch locations with backtest vs actual openings |
| **Brownfield Closings** | Close / relocate / reformat recommendations with scenario modeling |
| **De Novo Forecast** | Enter an address to predict 5-year deposit trajectory with uncertainty |
| **Performance Clusters** | Market-adjusted baselines, geographic clusters, posture recommendations |
| **Deposit Analysis** | Maturity curves, cohort analysis, per-capita metrics, OLS/GBM regression |
| **Trade Area & Spatial** | Drive-time isochrones, cannibalization detection, fair-share, expansion |
| **Whitespace & Opportunity** | Banking deserts, coverage gaps, opportunity scoring, competitive threats |
| **Branch Network Optimization** | MSA-level branch/deposit share S-curves, branch deficit targeting, saturation diagnostics |
| **National Strategy Insights** | National benchmarks, concentration diagnostics, growth white-space, bank-specific strategy signals |
| **Executive Strategy Brief** | Auto-generated strategic narrative with evidence tables, risks, and action priorities |

### Data Sources

- **FDIC** branch locations + Summary of Deposits (SOD 2024)
- **Census ACS** 5-year demographics (2022)
- **BEA** county GDP (optional)
- **Zillow** county home value index (ZHVI)
- **OpenRouteService** drive-time isochrones (optional)

### Assumptions & Limitations

- **Distance**: Uses haversine (straight-line) unless ORS key provided for drive-time.
- **Spatial catchments**: Uses ORS drive-time isochrones when available; falls back to haversine circle if ORS is unavailable.
- **Model trade areas**: Greenfield/Brownfield/De Novo/Performance feature engineering uses a configurable circular-radius approximation (default 3 mi) for consistent cross-market calibration.
- **De novo detection**: Heuristic-based (new establishments, excluding bulk acquisitions).
- **Cannibalization**: Huff/gravity estimate with distance decay; calibrate decay and capture assumptions to match bank-specific branch behavior.
- **Models**: GBM (Gradient Boosting Machine) on cross-sectional data captures non-linear patterns in historical observations; apply additional calibration for local conditions, timing, and execution effects before decisioning.
""")

# Landing page content
if "hub_data" not in st.session_state:
    _render_hub_overview_text()
else:
    st.session_state.setdefault("hub_show_overview", False)
    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("Overview", use_container_width=True):
            st.session_state["hub_show_overview"] = True
    with b2:
        if st.button("Loaded Snapshot", use_container_width=True):
            st.session_state["hub_show_overview"] = False

    if st.session_state.get("hub_show_overview", False):
        _render_hub_overview_text()
        st.stop()

    data = st.session_state["hub_data"]
    cfg = st.session_state["hub_cfg"]

    st.markdown("---")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Branches", f"{len(data['branches']):,}")
    col2.metric("Banks", f"{data['branches']['institution_name'].nunique():,}")
    col3.metric("Counties", f"{data['branches']['county'].nunique():,}")

    sod_ref = data.get("sod_filtered", data.get("sod"))
    if sod_ref is not None and not sod_ref.empty and "institution_name" in sod_ref.columns:
        target_mask = sod_ref["institution_name"].str.contains(
            cfg["target_bank"], case=False, na=False
        )
        col4.metric(f"{cfg['target_bank']} Branches (SOD)", f"{target_mask.sum():,}")
    else:
        target_mask = data["branches"]["institution_name"].str.contains(
            cfg["target_bank"], case=False, na=False
        )
        col4.metric(f"{cfg['target_bank']} Branches", f"{target_mask.sum():,}")

    if not data["sod"].empty and "deposits" in data["sod"].columns:
        total_deps = data["sod"]["deposits"].sum()
        col5.metric("Total SOD Deposits", f"${total_deps/1e9:.1f}B")
    else:
        col5.metric("SOD Deposits", "N/A")

    st.markdown("---")
    st.info("Navigate to the pages in the sidebar to explore capabilities.")

    # Quick bank distribution chart
    import plotly.express as px
    top_source = data.get("sod_filtered", data["branches"])
    top_banks = top_source["institution_name"].value_counts().head(15)
    fig = px.bar(
        x=top_banks.index, y=top_banks.values,
        title=f"Top 15 Banks by Branch Count in {cfg['state']}",
        labels={"x": "Bank", "y": "Branches"},
    )
    fig.update_xaxes(tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)
