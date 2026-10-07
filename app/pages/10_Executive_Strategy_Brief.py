"""Page 10: Executive strategy brief builder."""

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2] / "src"
_APP = Path(__file__).resolve().parents[1]
for p in [str(_SRC), str(_APP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from shared_components import (
    setup_page,
    get_data,
    get_cfg,
    get_national_data,
    load_all_national_data,
    render_analysis_help,
    export_button,
    render_sidebar,
    load_all_data,
    available_sod_years,
    render_data_notes,
)
from branch_hub.analysis.strategy_brief import (
    build_market_strategy_dataset,
    derive_main_insights,
    build_strategy_brief_markdown,
)

setup_page("Executive Strategy Brief")
sidebar_cfg = render_sidebar()
if sidebar_cfg.get("load_clicked"):
    with st.spinner(f"Loading data for {sidebar_cfg['state']}..."):
        loaded = load_all_data(sidebar_cfg)
    st.sidebar.success(f"Loaded {len(loaded['branches']):,} branches")
cfg = get_cfg()

st.markdown('<p class="main-header">Executive Strategy Brief Builder</p>', unsafe_allow_html=True)
st.caption("One-click synthesis of market priorities, risk hotspots, and action recommendations.")

render_analysis_help(
    "What This Feature Does",
    "Runs a full bank strategy synthesis pipeline and produces an exportable executive brief.",
    how_to_read=[
        "Choose scope and bank, then run analysis to generate action priorities.",
        "Use priority scores to sequence market-level workstreams.",
        "Use hotspot branches to focus tactical defensive or optimization actions.",
    ],
    limits=[
        "This is a decision-support layer over available public data and modeled heuristics.",
    ],
)

scope = st.radio(
    "Analysis Scope",
    ["State (Loaded Sidebar Data)", "National (Separate Load)"],
    horizontal=True,
    key="exec_scope",
)

branches_df = pd.DataFrame()
sod_df = pd.DataFrame()
market_col = "county"
scope_label = "State"

if scope == "State (Loaded Sidebar Data)":
    state_data = get_data()
    if not state_data:
        st.warning("State data is not loaded. Use the sidebar and click **Load Data** first.")
        st.stop()
    branches_df = state_data.get("branches", pd.DataFrame())
    sod_df = state_data.get("sod_filtered", state_data.get("sod", pd.DataFrame()))
    market_col = "county"
    scope_label = f"State: {state_data.get('state', cfg.get('state', 'Unknown'))}"
else:
    nat_year = st.selectbox("National SOD Year", available_sod_years(), key="exec_nat_year")
    if st.button("Load National Data for Strategy Brief", key="exec_load_nat"):
        with st.spinner("Loading national datasets..."):
            load_all_national_data(year=nat_year)
        st.success("National data loaded for strategy brief.")
    nat_data = get_national_data()
    if not nat_data:
        st.info("Click **Load National Data for Strategy Brief** to proceed.")
        st.stop()
    branches_df = nat_data.get("branches", pd.DataFrame())
    sod_df = nat_data.get("sod_filtered", nat_data.get("sod", pd.DataFrame()))
    market_col = "state_abbr"
    scope_label = "National (State-level markets)"

render_data_notes()

if branches_df.empty:
    st.warning("No branch data available for selected scope.")
    st.stop()

bank_options = sorted(branches_df["institution_name"].dropna().astype(str).unique().tolist())
default_bank = cfg.get("target_bank", st.session_state.get("sb_target_bank", bank_options[0] if bank_options else ""))
if bank_options:
    if default_bank not in bank_options:
        matching = [b for b in bank_options if default_bank.lower() in b.lower()]
        default_bank = matching[0] if matching else bank_options[0]
    target_bank = st.selectbox(
        "Target Bank",
        bank_options,
        index=bank_options.index(default_bank),
        key="exec_target_bank",
        help="This selection controls only the strategy brief analysis on this page.",
    )
else:
    st.warning("No bank options found in scope dataset.")
    st.stop()

colp1, colp2, colp3 = st.columns(3)
with colp1:
    comp_radius = st.slider("Competitor Radius (miles)", 1.0, 15.0, 5.0, 0.5, key="exec_comp_radius")
with colp2:
    top_n_markets = st.slider("Top Priority Markets", 5, 30, 12, 1, key="exec_top_markets")
with colp3:
    top_n_hotspots = st.slider("Top Branch Hotspots", 5, 30, 12, 1, key="exec_top_hotspots")

if st.button("Run Executive Strategy Brief", type="primary", key="exec_run"):
    with st.spinner("Running deep strategy analysis..."):
        result = build_market_strategy_dataset(
            branches_df=branches_df,
            sod_df=sod_df if not sod_df.empty else pd.DataFrame(),
            target_bank=target_bank,
            market_col=market_col,
            radius_miles=comp_radius,
        )
        insights = derive_main_insights(
            result,
            top_n_markets=top_n_markets,
            top_n_hotspots=top_n_hotspots,
        )
        report_md = build_strategy_brief_markdown(
            result,
            insights,
            scope_label=scope_label,
            top_n_markets=top_n_markets,
            top_n_hotspots=top_n_hotspots,
        )
        st.session_state["exec_brief_result"] = result
        st.session_state["exec_brief_insights"] = insights
        st.session_state["exec_brief_markdown"] = report_md
        st.session_state["exec_brief_scope"] = scope_label

if "exec_brief_result" not in st.session_state:
    st.info("Set parameters and click **Run Executive Strategy Brief**.")
    st.stop()

result = st.session_state["exec_brief_result"]
insights = st.session_state["exec_brief_insights"]
report_md = st.session_state["exec_brief_markdown"]

if result.get("status") != "success":
    st.error(result.get("message", "Strategy analysis failed."))
    st.stop()

market_df = result.get("market_strategy", pd.DataFrame())
branch_hotspots = result.get("target_branch_pressure", pd.DataFrame())
summary = result.get("summary", {})

if market_df.empty:
    st.warning("No market strategy output was generated for this bank.")
    st.stop()

st.markdown("---")
st.subheader("Strategy KPIs")
render_analysis_help(
    "KPI Summary",
    "High-level metrics for market coverage, strategic urgency, and bank share posture.",
    how_to_read=[
        "High-priority markets indicate where strategic action is most justified.",
        "Branch vs deposit share gap indicates relative network productivity.",
    ],
)

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Markets Analyzed", f"{summary.get('total_markets', 0):,}")
k2.metric("Presence Markets", f"{summary.get('target_presence_markets', 0):,}")
k3.metric("Zero-Presence Markets", f"{summary.get('zero_presence_markets', 0):,}")
k4.metric("High Priority (>=70)", f"{summary.get('high_priority_markets', 0):,}")
k5.metric("Branch Share", f"{summary.get('global_branch_share_pct', 0):.2f}%")
k6.metric("Deposit Share", f"{summary.get('global_deposit_share_pct', 0):.2f}%")

st.markdown("---")
st.subheader("Priority Market Actions")
render_analysis_help(
    "Market Action Layer",
    "Ranks markets by composite priority score and assigns recommended strategic actions.",
    how_to_read=[
        "Use top scores as the immediate pipeline for planning cycles.",
        "Review action reason to understand the dominant signal per market.",
    ],
)

top_markets = market_df.head(top_n_markets).copy()
fig_actions = px.bar(
    top_markets,
    x=market_col,
    y="priority_score",
    color="recommended_action",
    title=f"Top {len(top_markets)} Priority Markets",
    labels={market_col: "Market", "priority_score": "Priority Score"},
)
fig_actions.update_xaxes(tickangle=-45)
st.plotly_chart(fig_actions, use_container_width=True)

fig_share = px.scatter(
    top_markets,
    x="branch_share_pct",
    y="deposit_share_pct",
    color="recommended_action",
    size=np.log1p(top_markets["market_deposits"].fillna(0) + 1),
    hover_name=market_col,
    title="Branch Share vs Deposit Share (Top Priority Markets)",
    labels={"branch_share_pct": "Branch Share (%)", "deposit_share_pct": "Deposit Share (%)"},
)
line_max = max(
    1.0,
    float(max(top_markets["branch_share_pct"].max(), top_markets["deposit_share_pct"].max())),
)
fig_share.add_shape(
    type="line",
    x0=0,
    y0=0,
    x1=line_max,
    y1=line_max,
    line=dict(dash="dash", color="gray"),
)
st.plotly_chart(fig_share, use_container_width=True)

display_cols = [
    market_col,
    "recommended_action",
    "priority_score",
    "action_reason",
    "target_branches",
    "market_branches",
    "branch_share_pct",
    "deposit_share_pct",
    "avg_competitors_within_radius",
    "avg_nearest_own_miles",
    "avg_nearest_competitor_miles",
]
display_cols = [c for c in display_cols if c in market_df.columns]
market_display = market_df[display_cols].copy()
if "branch_share_pct" in market_display.columns:
    market_display["branch_share_pct"] = market_display["branch_share_pct"].apply(lambda x: f"{x:.2f}%")
if "deposit_share_pct" in market_display.columns:
    market_display["deposit_share_pct"] = market_display["deposit_share_pct"].apply(lambda x: f"{x:.2f}%")
if "avg_nearest_own_miles" in market_display.columns:
    market_display["avg_nearest_own_miles"] = market_display["avg_nearest_own_miles"].apply(lambda x: f"{x:.2f} mi" if pd.notna(x) else "N/A")
if "avg_nearest_competitor_miles" in market_display.columns:
    market_display["avg_nearest_competitor_miles"] = market_display["avg_nearest_competitor_miles"].apply(lambda x: f"{x:.2f} mi" if pd.notna(x) else "N/A")
st.dataframe(market_display.head(top_n_markets), hide_index=True, use_container_width=True)

st.markdown("---")
st.subheader("Branch Risk Hotspots")
render_analysis_help(
    "Hotspot Layer",
    "Highlights target branches under the greatest local competitive density.",
    how_to_read=[
        "High competitor count with short nearest competitor distance suggests elevated defense needs.",
        "Low nearest-own distance can indicate internal overlap optimization opportunity.",
    ],
)

if branch_hotspots.empty:
    st.info("No geocoded target branches available for hotspot diagnostics.")
else:
    hot_cols = [c for c in [
        "branch_name", "city", market_col,
        "competitors_within_radius", "nearest_competitor_miles", "nearest_own_miles",
    ] if c in branch_hotspots.columns]
    hotspot_display = branch_hotspots[hot_cols].copy()
    if "nearest_competitor_miles" in hotspot_display.columns:
        hotspot_display["nearest_competitor_miles"] = hotspot_display["nearest_competitor_miles"].apply(
            lambda x: f"{x:.2f} mi" if pd.notna(x) else "N/A"
        )
    if "nearest_own_miles" in hotspot_display.columns:
        hotspot_display["nearest_own_miles"] = hotspot_display["nearest_own_miles"].apply(
            lambda x: f"{x:.2f} mi" if pd.notna(x) else "N/A"
        )
    hotspot_display = hotspot_display.sort_values("competitors_within_radius", ascending=False).head(top_n_hotspots)
    st.dataframe(hotspot_display, hide_index=True, use_container_width=True)

st.markdown("---")
st.subheader("Main Insights")
render_analysis_help(
    "Insight Output",
    "Summarized strategic narrative generated from the full analysis outputs.",
    how_to_read=[
        "Use headlines for executive framing.",
        "Use priority markets and hotspots for action planning and workstream ownership.",
    ],
)

ic1, ic2, ic3 = st.columns(3)
with ic1:
    st.markdown("**Headlines**")
    for line in insights.get("headline", []):
        st.markdown(f"- {line}")
with ic2:
    st.markdown("**Priority Market Narratives**")
    for line in insights.get("priority_markets", []):
        st.markdown(f"- {line}")
with ic3:
    st.markdown("**Risk Hotspots**")
    for line in insights.get("risk_hotspots", []):
        st.markdown(f"- {line}")

st.markdown("---")
st.subheader("Exports")
st.download_button(
    "Download Executive Strategy Brief (.md)",
    data=report_md,
    file_name=f"executive_strategy_brief_{target_bank.replace(' ', '_').lower()}.md",
    mime="text/markdown",
)
export_button(market_df, "executive_strategy_markets.csv", "Export Market Strategy CSV")
if not branch_hotspots.empty:
    export_button(branch_hotspots, "executive_strategy_hotspots.csv", "Export Branch Hotspots CSV")
