"""Page 7: Trade Area & Spatial Analysis — isochrones, cannibalization, fair-share, expansion."""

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
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

from shared_components import (
    setup_page,
    require_data,
    get_data,
    get_cfg,
    export_button,
    render_analysis_help,
)
from branch_hub.utils.config import ORS_API_KEY

setup_page("Trade Area & Spatial")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">Trade Area & Spatial Analysis</p>', unsafe_allow_html=True)
st.caption(f"State: **{cfg['state']}** | Target Bank: **{cfg['target_bank']}**")

branches = data["branches"]
sod = data.get("sod_filtered", data.get("sod", pd.DataFrame()))
demographics = data.get("demographics", pd.DataFrame())
target_bank = cfg["target_bank"]

from branch_hub.analysis.spatial import (
    drive_time_catchment, detect_cannibalization,
    fair_share_analysis, identify_expansion_opportunities,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Drive-Time Catchment", "Cannibalization", "Fair-Share", "Expansion Opportunities",
])

# ── Tab 1: Drive-Time Catchment ─────────────────────────────────────────
with tab1:
    st.subheader("Drive-Time Catchment Analysis")
    render_analysis_help(
        "Drive-Time Catchment",
        "Measures branch catchment footprint and local competitive density around a selected branch.",
        how_to_read=[
            "Compare own branch count vs competitor count inside the catchment.",
            "Use unique bank count to assess competitive fragmentation.",
        ],
        limits=[
            "Fallback uses circular distance when ORS isochrones are unavailable.",
        ],
    )

    # Let user pick a branch
    target_branches = branches[
        branches["institution_name"].str.contains(target_bank, case=False, na=False)
    ].dropna(subset=["latitude", "longitude"])

    if target_branches.empty:
        st.warning(f"No branches found for '{target_bank}'. Check the target bank name.")
    else:
        branch_options = {}
        for _, r in target_branches.iterrows():
            label = f"{r.get('branch_name', 'Branch')} - {r.get('city', '')} ({r.get('address', '')})"
            branch_options[label] = (r["latitude"], r["longitude"])

        selected = st.selectbox("Select a branch", list(branch_options.keys()), key="dt_branch")
        lat, lon = branch_options[selected]

        col1, col2 = st.columns(2)
        with col1:
            minutes = st.slider("Drive time (minutes)", 5, 30, 10, key="dt_min")
        with col2:
            use_ors = st.checkbox("Use ORS isochrone (if key available)", value=bool(ORS_API_KEY))

        api_key = ORS_API_KEY if use_ors else None
        if use_ors and not ORS_API_KEY:
            st.warning(
                "ORS is enabled but no `ORS_API_KEY` was found. "
                "Set it in Streamlit secrets/environment to use true isochrones; "
                "falling back to haversine catchment for now."
            )

        with st.spinner("Computing catchment..."):
            result = drive_time_catchment(lat, lon, branches, target_bank=target_bank, minutes=minutes, api_key=api_key)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Method", result["method"].upper())
        c2.metric("Area", f"{result['area_sq_miles']:.1f} sq mi")
        c3.metric("Own Branches", result["own_count"])
        c4.metric("Competitors", result["competitor_count"])

        # Map
        m = folium.Map(location=[lat, lon], zoom_start=12)
        folium.Marker([lat, lon], popup="Selected Branch", icon=folium.Icon(color="red", icon="star")).add_to(m)

        if result["geojson"]:
            folium.GeoJson(result["geojson"], style_function=lambda x: {"fillColor": "#2e86c1", "color": "#1a5276", "fillOpacity": 0.2}).add_to(m)
        else:
            folium.Circle([lat, lon], radius=result["radius_miles"] * 1609.34, color="#2e86c1", fill=True, fill_opacity=0.15).add_to(m)

        bw = result["branches_within"]
        if not bw.empty:
            for _, r in bw.iterrows():
                is_own = target_bank.lower() in str(r.get("institution_name", "")).lower()
                color = "blue" if is_own else "gray"
                dep_str = f"<br>Deposits: ${r['deposits']/1e6:.1f}M" if pd.notna(r.get("deposits")) else ""
                folium.CircleMarker(
                    [r["latitude"], r["longitude"]], radius=5, color=color, fill=True,
                    popup=f"<b>{r['institution_name']}</b>{dep_str}",
                ).add_to(m)

        st_folium(m, width=None, height=500, returned_objects=[])

        st.write(f"**{result['unique_banks']}** unique banks within catchment")
        if not bw.empty:
            bank_counts = bw["institution_name"].value_counts().head(10)
            fig = px.bar(x=bank_counts.index, y=bank_counts.values, labels={"x": "Bank", "y": "Branches"}, title="Banks in Catchment")
            fig.update_xaxes(tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)


# ── Tab 2: Cannibalization Detection ────────────────────────────────────
with tab2:
    st.subheader("Same-Bank Cannibalization Detection")
    render_analysis_help(
        "Cannibalization Detection",
        "Flags branches with nearby same-bank neighbors that may split demand.",
        how_to_read=[
            "High-risk branches are tightly spaced and candidates for format or overlap review.",
        ],
        limits=[
            "Distance-only risk does not include demand elasticity or branch specialization.",
        ],
    )

    source_df = sod if not sod.empty else branches
    with st.spinner("Detecting cannibalization..."):
        cann = detect_cannibalization(source_df, target_bank)

    if cann.empty:
        st.info(f"No branches found for '{target_bank}'.")
    else:
        # Summary
        risk_counts = cann["cannibalization_risk"].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Branches", len(cann))
        c2.metric("High Risk (<1mi)", int(risk_counts.get("High (<1mi)", 0)))
        c3.metric("Medium Risk (1-3mi)", int(risk_counts.get("Medium (1-3mi)", 0)))

        # Map
        valid_cann = cann.dropna(subset=["latitude", "longitude"])
        if not valid_cann.empty:
            m = folium.Map(location=[valid_cann["latitude"].median(), valid_cann["longitude"].median()], zoom_start=9)
            color_map = {"High (<1mi)": "red", "Medium (1-3mi)": "orange", "Low (3-5mi)": "yellow", "None (>5mi)": "green"}
            for _, r in valid_cann.iterrows():
                risk = r.get("cannibalization_risk", "None (>5mi)")
                folium.CircleMarker(
                    [r["latitude"], r["longitude"]], radius=6,
                    color=color_map.get(risk, "green"), fill=True, fill_opacity=0.8,
                    popup=f"<b>{r.get('branch_name', '')}</b><br>Risk: {risk}<br>Nearest: {r.get('nearest_same_bank_distance', 0):.1f} mi",
                ).add_to(m)
            st_folium(m, width=None, height=500, returned_objects=[])

        # Risk distribution
        fig = px.pie(values=risk_counts.values, names=risk_counts.index, title="Cannibalization Risk Distribution")
        st.plotly_chart(fig, use_container_width=True)

        # Detail table
        if "nearest_same_bank_distance" in cann.columns:
            display = cann.sort_values("nearest_same_bank_distance")[
                [c for c in ["branch_name", "city", "nearest_same_bank_distance", "nearest_same_bank_name", "cannibalization_risk"] if c in cann.columns]
            ].head(20).copy()
            if "nearest_same_bank_distance" in display.columns:
                display["nearest_same_bank_distance"] = display["nearest_same_bank_distance"].apply(lambda x: f"{x:.1f} mi")
            st.dataframe(display, hide_index=True, use_container_width=True)

        export_button(cann, "cannibalization_analysis.csv")


# ── Tab 3: Fair-Share Analysis ──────────────────────────────────────────
with tab3:
    st.subheader("Fair-Share Branch Analysis by County")
    render_analysis_help(
        "Fair-Share Analysis",
        "Compares actual target bank branch counts to expected branch share by county structure.",
        how_to_read=[
            "Positive branch gap indicates potential under-presence.",
            "Negative branch gap can indicate relative over-presence.",
        ],
        limits=[
            "Fair-share benchmark uses structural averages and is not a full profitability model.",
        ],
    )

    source_df = sod if not sod.empty else branches
    with st.spinner("Computing fair-share..."):
        fs = fair_share_analysis(source_df, demographics, target_bank)

    if fs.empty:
        st.info("Not enough data for fair-share analysis.")
    else:
        # Summary
        underserved = fs[fs["branch_gap"] > 0]
        overserved = fs[fs["branch_gap"] < 0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Counties Analyzed", len(fs))
        c2.metric("Underserved Counties", len(underserved))
        c3.metric("Overserved Counties", len(overserved))

        # Gap chart
        top_gaps = fs.nlargest(15, "branch_gap")
        fig = px.bar(
            top_gaps, x="county", y="branch_gap",
            color="branch_gap", color_continuous_scale="RdYlGn",
            title=f"Top Counties Where {target_bank} is Under Fair-Share",
            labels={"branch_gap": "Branch Gap (Fair Share - Actual)", "county": "County"},
        )
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

        # Market share
        if "market_share_pct" in fs.columns:
            fig2 = px.bar(
                fs.nlargest(15, "total_branches"), x="county", y="market_share_pct",
                title=f"{target_bank} Market Share by County (top 15 by size)",
                labels={"market_share_pct": "Market Share (%)", "county": "County"},
            )
            fig2.update_xaxes(tickangle=-45)
            st.plotly_chart(fig2, use_container_width=True)

        # Detail table
        display_cols = [c for c in ["county", "total_branches", "target_branches", "fair_share", "branch_gap", "market_share_pct", "opportunity_score"] if c in fs.columns]
        st.dataframe(fs[display_cols].head(20), hide_index=True, use_container_width=True)
        export_button(fs, "fair_share_analysis.csv")


# ── Tab 4: Expansion Opportunities ──────────────────────────────────────
with tab4:
    st.subheader("Expansion Opportunities (Zero-Presence Counties)")
    render_analysis_help(
        "Zero-Presence Expansion",
        "Identifies counties with competitor activity where the target bank has no branch presence.",
        how_to_read=[
            "Higher expansion scores indicate stronger structural entry opportunities.",
        ],
        limits=[
            "Scores are screening-level and should be validated with site-level feasibility.",
        ],
    )
    st.caption(
        "Expansion score formula: `100 * total_branches - 30 * num_banks + population / 1000`. "
        "Higher score = larger market activity with relatively less fragmentation."
    )

    min_pop = st.slider("Minimum population", 10_000, 200_000, 50_000, 10_000, key="exp_minpop")
    source_df = sod if not sod.empty else branches
    if demographics.empty:
        st.warning(
            "Demographics are unavailable, so minimum population filtering cannot be applied. "
            "Load Census demographics to activate this filter."
        )

    with st.spinner("Identifying expansion opportunities..."):
        exp = identify_expansion_opportunities(
            source_df,
            demographics,
            target_bank,
            min_population=min_pop if not demographics.empty else 0,
        )

    if exp.empty:
        st.info(f"No zero-presence counties found with population >= {min_pop:,}.")
    else:
        st.success(f"Found {len(exp)} counties where {target_bank} has zero presence")

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Opportunity Counties", len(exp))
        with c2:
            if "population" in exp.columns:
                st.metric("Combined Population", f"{exp['population'].sum()/1e6:.1f}M")

        # Top opportunities
        display_cols = [c for c in ["county", "total_branches", "num_banks", "population", "median_income", "expansion_score"] if c in exp.columns]
        st.dataframe(exp[display_cols].head(20), hide_index=True, use_container_width=True)

        # Chart
        top_exp = exp.head(15)
        fig = px.bar(
            top_exp, x="county", y="expansion_score",
            color="total_branches" if "total_branches" in top_exp.columns else None,
            title="Top Expansion Opportunities",
            labels={"expansion_score": "Expansion Score", "county": "County"},
        )
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

        export_button(exp, "expansion_opportunities.csv")
