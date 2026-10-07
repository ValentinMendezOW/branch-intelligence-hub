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
from shared_components import setup_page, render_sidebar, load_all_data, render_data_notes

setup_page()

st.markdown('<p class="main-header">Overview</p>', unsafe_allow_html=True)
st.caption("Market intelligence. Network decisions. A clearer view of where to grow.")

cfg = render_sidebar()

if cfg["load_clicked"]:
    with st.spinner(f"Loading data for {cfg['state']}..."):
        data = load_all_data(cfg)
    st.sidebar.success(f"Loaded {len(data['branches']):,} branches")
    st.session_state["hub_show_overview"] = False

render_data_notes()


def _render_hub_overview_text():
    st.markdown('''
<div class="hub-hero">
  <span class="eyebrow">Branch network intelligence</span>
  <h2>See the market.<br>Shape your network.</h2>
  <p>Connect market opportunity, branch performance and deposit potential
  in one workspace for your next network decision.</p>
</div>''', unsafe_allow_html=True)
    st.subheader("Getting started")
    steps = [
        ("01 / Set your market", "Choose a state and target bank in the sidebar."),
        ("02 / Load your data", "Start with the latest available releases, or add a historical range."),
        ("03 / Explore a decision", "Open an analysis below. Your market selections stay with you."),
    ]
    for column, (title, description) in zip(st.columns(3), steps):
        with column:
            st.markdown(f'<div class="hub-step"><strong>{title}</strong><p>{description}</p></div>', unsafe_allow_html=True)
    st.subheader("Your analysis workspace")
    groups = [
        ("Understand the market", [
            ("01_Market_Overview", "Market Overview", "Market size, county rankings and the competitive landscape."),
            ("06_Deposit_Analysis", "Deposit Analysis", "Maturity curves, opening cohorts and historical deposit performance."),
            ("09_National_Strategy_Insights", "National Strategy Insights", "Benchmark your bank against the national market."),
        ]),
        ("Shape the network", [
            ("02_Greenfield_Openings", "Greenfield Openings", "Find and rank new locations, then backtest the opportunity."),
            ("03_Brownfield_Closings", "Brownfield Closings", "Compare closure, relocation and reformatting scenarios."),
            ("04_DeNovo_Forecast", "De Novo Forecast", "Estimate deposit potential and the path to branch maturity."),
            ("08_Branch_Network_Optimization", "Branch Network Optimization", "Translate MSA market position into network scenarios."),
        ]),
        ("Prioritize action", [
            ("05_Performance_Clusters", "Performance Clusters", "Compare local performance and identify branch priorities."),
            ("07_Trade_Area_Spatial", "Trade Area & Spatial", "Explore catchments, overlap and expansion opportunities."),
            ("08_Whitespace_Opportunity", "Whitespace & Opportunity", "Spot coverage gaps and underserved markets."),
            ("10_Executive_Strategy_Brief", "Executive Strategy Brief", "Turn evidence into a focused set of strategic actions."),
        ]),
    ]
    for column, (title, modules) in zip(st.columns(3), groups):
        with column:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                for path, label, description in modules:
                    if hasattr(st, "page_link"):
                        st.page_link(f"pages/{path}.py", label=label)
                    else:
                        st.markdown(f"**{label}**")
                    st.caption(description)
    with st.expander("Data sources & methodology", expanded=False):
        st.markdown("""
**Sources:** FDIC locations and Summary of Deposits; Census ACS 5-year demographics;
BEA county GDP; Zillow home values; OpenRouteService drive times; and the supplied
tract-level demographic series. The sidebar's **Data sources & freshness** footnote
shows actual reporting periods and retrieval status after loading.

**Spatial catchments** use ORS drive-time isochrones when available, with an identified
straight-line circular fallback. Model feature engineering uses the configured radius
for consistent cross-market calibration.

**De novo detection** uses establishment history and excludes bulk acquisitions.
**Cannibalization** uses a Huff/gravity estimate with distance decay; calibrate decay
and capture assumptions to the bank's observed behavior.

**Models:** GBM means Gradient Boosting Machine. Apply additional calibration for
local conditions, timing and execution effects before making a network decision.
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
