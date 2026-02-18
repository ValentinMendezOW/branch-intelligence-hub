"""Page 1: Market Segmentation & Overview."""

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
import folium
from streamlit_folium import st_folium
from folium.plugins import MarkerCluster

from shared_components import (
    setup_page,
    require_data,
    get_data,
    get_cfg,
    export_button,
    render_analysis_help,
)

setup_page("Market Overview")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">Market Overview</p>', unsafe_allow_html=True)
st.caption(f"State: **{cfg['state']}** | Target Bank: **{cfg['target_bank']}**")

branches = data["branches"]
demographics = data["demographics"]
sod = data.get("sod", pd.DataFrame())

# --- Metrics ---
render_analysis_help(
    "State Summary Metrics",
    "A quick snapshot of market scale and demographic context for the selected state.",
    how_to_read=[
        "Use these as baseline context before drilling into county and branch-level detail.",
        "If demographics are unavailable, add a Census API key in the sidebar.",
    ],
    limits=[
        "These are descriptive metrics and not forecasts.",
    ],
)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Branches", f"{len(branches):,}")
col2.metric("Unique Banks", f"{branches['institution_name'].nunique():,}")
if not demographics.empty:
    col3.metric("Total Population", f"{demographics['population'].sum()/1e6:.1f}M")
    col4.metric("Median Income", f"${demographics['median_income'].median()/1000:.0f}K")
else:
    col3.metric("Population", "N/A (no Census key)")
    col4.metric("Income", "N/A")

st.markdown("---")

# --- Demographics tables ---
if not demographics.empty:
    render_analysis_help(
        "County Demographic Leaders",
        "Ranks counties by population and by median income to highlight scale and affluence hotspots.",
        how_to_read=[
            "High-population counties indicate volume potential.",
            "High-income counties can support higher deposit intensity.",
        ],
        limits=[
            "County-level averages can hide neighborhood-level variation.",
        ],
    )
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top Counties by Population")
        top_pop = demographics.nlargest(10, "population")[["NAME", "population", "median_income"]].copy()
        top_pop["population"] = top_pop["population"].apply(lambda x: f"{x/1000:.0f}K")
        top_pop["median_income"] = top_pop["median_income"].apply(lambda x: f"${x/1000:.0f}K")
        top_pop.columns = ["County", "Population", "Median Income"]
        st.dataframe(top_pop, hide_index=True)
    with c2:
        st.subheader("Top Counties by Income")
        top_inc = demographics.nlargest(10, "median_income")[["NAME", "population", "median_income"]].copy()
        top_inc["population"] = top_inc["population"].apply(lambda x: f"{x/1000:.0f}K")
        top_inc["median_income"] = top_inc["median_income"].apply(lambda x: f"${x/1000:.0f}K")
        top_inc.columns = ["County", "Population", "Median Income"]
        st.dataframe(top_inc, hide_index=True)

# --- Branch map ---
st.markdown("---")
st.subheader("Branch Map")
render_analysis_help(
    "Branch Footprint Map",
    "Shows branch locations and helps compare target bank footprint versus the full market.",
    how_to_read=[
        "Enable target-only mode to inspect your own network concentration.",
        "Use popups to inspect branch-level deposit context where available.",
    ],
    limits=[
        "Map uses point locations only and does not represent drive-time coverage polygons.",
    ],
)

valid = branches.dropna(subset=["latitude", "longitude"])
if not valid.empty:
    target = cfg["target_bank"]
    show_target = st.checkbox("Show target bank only", value=False)
    if show_target:
        map_df = valid[valid["institution_name"].str.contains(target, case=False, na=False)]
    else:
        map_df = valid

    if not map_df.empty:
        m = folium.Map(location=[map_df["latitude"].median(), map_df["longitude"].median()], zoom_start=8)
        mc = MarkerCluster().add_to(m)
        for _, r in map_df.iterrows():
            is_target = target.lower() in str(r.get("institution_name", "")).lower()
            dep_str = f"<br>Deposits: ${r['deposits']/1e6:.1f}M" if pd.notna(r.get("deposits")) else ""
            folium.Marker(
                [r["latitude"], r["longitude"]],
                popup=f"<b>{r['institution_name']}</b><br>{r.get('branch_name','')}<br>{r['city']}{dep_str}",
                icon=folium.Icon(color="blue" if is_target else "gray", icon="info-sign"),
            ).add_to(mc)
        st_folium(m, width=None, height=550, returned_objects=[])
        st.caption(f"Showing {len(map_df):,} branches")

# --- Bank distribution ---
st.markdown("---")
st.subheader("Branch Distribution by Bank")
render_analysis_help(
    "Branch Distribution",
    "Compares the largest institutions by branch count in this state.",
    how_to_read=[
        "Large share by a few banks suggests structural concentration in branch presence.",
    ],
    limits=[
        "Branch count is not the same as deposit share or profitability.",
    ],
)
top_banks = branches["institution_name"].value_counts().head(15)
fig = px.bar(x=top_banks.index, y=top_banks.values, labels={"x": "Bank", "y": "Branches"})
fig.update_xaxes(tickangle=-45)
st.plotly_chart(fig, use_container_width=True)

# --- Competition HHI ---
if not sod.empty and "deposits" in sod.columns:
    st.markdown("---")
    st.subheader("Market Concentration (HHI by County)")
    render_analysis_help(
        "HHI Concentration",
        "HHI summarizes county-level concentration of deposit share across banks.",
        how_to_read=[
            "Higher HHI means more concentrated markets; lower HHI means more fragmented competition.",
        ],
        limits=[
            "HHI is based on SOD deposits and does not capture product-level competition.",
        ],
    )
    from branch_hub.features.feature_builder import compute_county_competition
    comp = compute_county_competition(sod)
    if not comp.empty:
        comp_display = comp.nlargest(15, "hhi")[["county", "num_banks", "num_branches", "total_deposits", "hhi"]].copy()
        comp_display["total_deposits"] = comp_display["total_deposits"].apply(lambda x: f"${x/1e9:.2f}B")
        comp_display["hhi"] = comp_display["hhi"].apply(lambda x: f"{x:.0f}")
        comp_display.columns = ["County", "Banks", "Branches", "Total Deposits", "HHI"]
        st.dataframe(comp_display, hide_index=True, use_container_width=True)
        export_button(comp, "market_competition.csv", "Export Competition Data")

# --- LMI / CRA indicators ---
if not demographics.empty and "is_lmi" in demographics.columns:
    st.markdown("---")
    st.subheader("LMI / CRA Indicators")
    render_analysis_help(
        "LMI and CRA Priorities",
        "Highlights low-to-moderate income counties and CRA-priority segments.",
        how_to_read=[
            "Use this to align expansion and service strategies with CRA priorities.",
        ],
        limits=[
            "County-level flags do not replace tract-level CRA analysis.",
        ],
    )
    lmi_count = demographics["is_lmi"].sum()
    total_counties = len(demographics)
    lmi_pop = demographics.loc[demographics["is_lmi"], "population"].sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("LMI Counties", f"{lmi_count} / {total_counties}")
    c2.metric("LMI Population", f"{lmi_pop/1e6:.1f}M")
    if "cra_priority" in demographics.columns:
        critical = (demographics["cra_priority"] == "Critical").sum()
        high = (demographics["cra_priority"] == "High").sum()
        c3.metric("CRA Priority (High/Critical)", f"{high} / {critical}")

    lmi_display = demographics[demographics["is_lmi"]].nlargest(10, "population")[
        [c for c in ["NAME", "population", "median_income", "cra_priority"] if c in demographics.columns]
    ].copy()
    if not lmi_display.empty:
        if "population" in lmi_display.columns:
            lmi_display["population"] = lmi_display["population"].apply(lambda x: f"{x/1000:.0f}K")
        if "median_income" in lmi_display.columns:
            lmi_display["median_income"] = lmi_display["median_income"].apply(lambda x: f"${x/1000:.0f}K")
        st.dataframe(lmi_display, hide_index=True, use_container_width=True)

# --- Per-capita summary ---
if not sod.empty and not demographics.empty:
    st.markdown("---")
    st.subheader("Per-Capita Banking Summary")
    render_analysis_help(
        "Per-Capita Banking",
        "Normalizes deposits and branch counts by population for cross-county comparability.",
        how_to_read=[
            "Higher deposits-per-capita can indicate stronger wallet depth.",
            "Higher people-per-branch can indicate potential service gaps.",
        ],
        limits=[
            "County boundaries and population distribution can bias simple per-capita ratios.",
        ],
    )
    from branch_hub.features.feature_builder import compute_per_capita_metrics
    pc = compute_per_capita_metrics(sod, demographics)
    if not pc.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Deposits/Capita", f"${pc['deposits_per_capita'].mean():,.0f}")
        c2.metric("Avg Branches/10K Pop", f"{pc['branches_per_10K'].mean():.1f}")
        c3.metric("Avg People/Branch", f"{pc['people_per_branch'].mean():,.0f}")

# --- GDP ---
gdp = data.get("gdp", pd.DataFrame())
if not gdp.empty:
    st.markdown("---")
    st.subheader("County GDP")
    render_analysis_help(
        "County GDP",
        "Shows the largest local economies as a macro context signal for banking demand.",
        how_to_read=[
            "Use alongside branch and demographic metrics for market prioritization.",
        ],
        limits=[
            "GDP is directional context, not a direct estimate of branch-level deposits.",
        ],
    )
    top_gdp = gdp.nlargest(10, "gdp_millions")[["county_name", "gdp_millions"]].copy()
    top_gdp["gdp_millions"] = top_gdp["gdp_millions"].apply(lambda x: f"${x:,.0f}M")
    top_gdp.columns = ["County", "GDP"]
    st.dataframe(top_gdp, hide_index=True)
