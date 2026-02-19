"""Page 8: Whitespace & Opportunity Analysis — deserts, gaps, scoring, threats, market share."""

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
from folium.plugins import HeatMap

from shared_components import (
    setup_page,
    require_data,
    get_data,
    get_cfg,
    export_button,
    render_analysis_help,
)

setup_page("Whitespace & Opportunity")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">Whitespace & Opportunity Analysis</p>', unsafe_allow_html=True)
st.caption(f"State: **{cfg['state']}** | Target Bank: **{cfg['target_bank']}**")

branches = data["branches"]
sod = data.get("sod_filtered", data.get("sod", pd.DataFrame()))
demographics = data.get("demographics", pd.DataFrame())
target_bank = cfg["target_bank"]

from branch_hub.analysis.whitespace import (
    identify_banking_deserts, coverage_gap_grid,
    opportunity_scoring, competitive_threats, market_share_by_county,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Banking Deserts", "Coverage Gaps", "Opportunity Scoring",
    "Competitive Threats", "Market Share",
])

# ── Tab 1: Banking Deserts ──────────────────────────────────────────────
with tab1:
    st.subheader("Banking Deserts: Underserved Counties")
    render_analysis_help(
        "Banking Deserts",
        "Finds high-population counties with low branch availability.",
        how_to_read=[
            "People-per-branch highlights potential service pressure.",
            "Use income and population context to prioritize actionable deserts.",
        ],
        limits=[
            "County-level definition may miss tract-level underserved pockets.",
        ],
    )

    if demographics.empty:
        st.warning("Demographics data required — add a Census API key in the sidebar.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            pop_thresh = st.slider("Min population", 10_000, 200_000, 50_000, 10_000, key="desert_pop")
        with col2:
            branch_thresh = st.slider("Max branches (desert threshold)", 1, 20, 5, key="desert_br")

        source_df = sod if not sod.empty else branches
        deserts = identify_banking_deserts(demographics, source_df, population_threshold=pop_thresh, branch_threshold=branch_thresh)

        if deserts.empty:
            st.info("No banking deserts found with current thresholds.")
        else:
            st.warning(f"Found {len(deserts)} banking desert counties")

            c1, c2, c3 = st.columns(3)
            c1.metric("Desert Counties", len(deserts))
            c2.metric("Affected Population", f"{deserts['population'].sum()/1e6:.1f}M")
            c3.metric("Avg People/Branch", f"{deserts['people_per_branch'].mean():,.0f}")

            # Table
            display_cols = [c for c in ["NAME", "population", "branch_count", "people_per_branch", "median_income"] if c in deserts.columns]
            display = deserts[display_cols].copy()
            if "population" in display.columns:
                display["population"] = display["population"].apply(lambda x: f"{x/1000:.0f}K")
            if "people_per_branch" in display.columns:
                display["people_per_branch"] = display["people_per_branch"].apply(lambda x: f"{x:,.0f}")
            if "median_income" in display.columns:
                display["median_income"] = display["median_income"].apply(lambda x: f"${x/1000:.0f}K" if pd.notna(x) else "N/A")
            st.dataframe(display, hide_index=True, use_container_width=True)

            # Chart
            fig = px.bar(
                deserts.head(15), x="NAME", y="people_per_branch",
                title="Top Banking Deserts by People per Branch",
                labels={"people_per_branch": "People per Branch", "NAME": "County"},
            )
            fig.update_xaxes(tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

            export_button(deserts, "banking_deserts.csv")


# ── Tab 2: Coverage Gaps ────────────────────────────────────────────────
with tab2:
    st.subheader("Branch Coverage Gap Analysis")
    render_analysis_help(
        "Coverage Gaps",
        "Uses a spatial grid to estimate distance from each point to the nearest branch and flag large gaps.",
        how_to_read=[
            "Gap points above threshold indicate potential network blind spots.",
            "Distance distribution reveals how much of the market is beyond convenient reach.",
        ],
        limits=[
            "Grid analysis is geometric and does not directly model traffic patterns.",
        ],
    )

    col1, col2 = st.columns(2)
    with col1:
        resolution = st.slider("Grid resolution (miles)", 1.0, 5.0, 2.0, 0.5, key="gap_res")
    with col2:
        max_dist = st.slider("Gap threshold (miles from nearest branch)", 3.0, 20.0, 10.0, 1.0, key="gap_dist")

    source_df = sod if not sod.empty else branches
    with st.spinner("Generating coverage grid..."):
        grid = coverage_gap_grid(source_df, resolution_miles=resolution, max_distance_miles=max_dist)

    if grid.empty:
        st.info("No branch data with coordinates available.")
    else:
        gaps = grid[grid["is_gap"]]
        total_points = len(grid)
        gap_points = len(gaps)

        c1, c2, c3 = st.columns(3)
        c1.metric("Grid Points", f"{total_points:,}")
        c2.metric("Gap Points", f"{gap_points:,}")
        c3.metric("Coverage %", f"{(1 - gap_points/total_points)*100:.1f}%")

        # Heatmap of gaps
        if not gaps.empty:
            center_lat = grid["latitude"].median()
            center_lon = grid["longitude"].median()
            m = folium.Map(location=[center_lat, center_lon], zoom_start=8)

            # Show gaps as heat
            heat_data = gaps[["latitude", "longitude", "nearest_branch_miles"]].values.tolist()
            HeatMap(heat_data, radius=15, blur=10, max_zoom=13).add_to(m)

            # Add branch markers
            valid_br = source_df.dropna(subset=["latitude", "longitude"])
            for _, r in valid_br.sample(min(200, len(valid_br)), random_state=42).iterrows():
                folium.CircleMarker(
                    [r["latitude"], r["longitude"]], radius=3,
                    color="blue", fill=True, fill_opacity=0.6,
                ).add_to(m)

            st_folium(m, width=None, height=500, returned_objects=[])
            st.caption("Heatmap shows areas far from any branch (warmer = further)")

        # Distribution of distances
        fig = px.histogram(
            grid, x="nearest_branch_miles", nbins=50,
            title="Distribution of Distance to Nearest Branch",
            labels={"nearest_branch_miles": "Distance to Nearest Branch (miles)"},
        )
        fig.add_vline(x=max_dist, line_dash="dash", line_color="red", annotation_text=f"Gap threshold ({max_dist} mi)")
        st.plotly_chart(fig, use_container_width=True)


# ── Tab 3: Opportunity Scoring ──────────────────────────────────────────
with tab3:
    st.subheader("Multi-Factor Opportunity Scoring by County")
    render_analysis_help(
        "Opportunity Scoring",
        "Ranks counties with a weighted macro-demographic score adjusted for current branch density.",
        how_to_read=[
            "Adjusted score is best for prioritization because it penalizes already saturated counties.",
        ],
        limits=[
            "Weights are configurable heuristics and should be tuned to strategy.",
        ],
    )

    if demographics.empty:
        st.warning("Demographics data required — add a Census API key in the sidebar.")
    else:
        source_df = sod if not sod.empty else branches
        with st.spinner("Computing opportunity scores..."):
            opp = opportunity_scoring(demographics, source_df)

        if opp.empty:
            st.info("Could not compute opportunity scores.")
        else:
            # Top opportunities
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Counties Scored", len(opp))
            with c2:
                if "adjusted_opportunity_score" in opp.columns:
                    top_name = opp.iloc[0].get("NAME", "N/A")
                    st.metric("Top Opportunity", top_name)

            # Score distribution
            score_col = "adjusted_opportunity_score" if "adjusted_opportunity_score" in opp.columns else "opportunity_score"
            fig = px.histogram(opp, x=score_col, nbins=30, title="Opportunity Score Distribution")
            st.plotly_chart(fig, use_container_width=True)

            # Top N
            top_n = st.slider("Show top N", 5, 30, 15, key="opp_topn")
            top_opp = opp.head(top_n)

            fig2 = px.bar(
                top_opp, x="NAME", y=score_col,
                color=score_col, color_continuous_scale="Viridis",
                title=f"Top {top_n} Opportunity Counties",
                labels={score_col: "Adjusted Score", "NAME": "County"},
            )
            fig2.update_xaxes(tickangle=-45)
            st.plotly_chart(fig2, use_container_width=True)

            # Detail table
            display_cols = [c for c in [
                "NAME", "population", "median_income", "opportunity_score",
                "existing_branches", "adjusted_opportunity_score",
            ] if c in opp.columns]
            display = opp[display_cols].head(20).copy()
            if "population" in display.columns:
                display["population"] = display["population"].apply(lambda x: f"{x/1000:.0f}K" if pd.notna(x) else "N/A")
            if "median_income" in display.columns:
                display["median_income"] = display["median_income"].apply(lambda x: f"${x/1000:.0f}K" if pd.notna(x) else "N/A")
            st.dataframe(display, hide_index=True, use_container_width=True)

            export_button(opp, "opportunity_scores.csv")


# ── Tab 4: Competitive Threats ──────────────────────────────────────────
with tab4:
    st.subheader("Competitive Threat Analysis")
    render_analysis_help(
        "Competitive Threats",
        "Counts nearby competitor branches around each target branch and assigns threat tiers.",
        how_to_read=[
            "Higher nearby competitor count implies stronger local pressure and potential share defense needs.",
        ],
        limits=[
            "Threat tiers are density-based and do not account for brand strength or branch size.",
        ],
    )

    radius = st.slider("Competitor radius (miles)", 1.0, 10.0, 5.0, 0.5, key="threat_radius")

    source_df = sod if not sod.empty else branches
    with st.spinner("Analyzing competitive threats..."):
        threats = competitive_threats(source_df, target_bank, radius_miles=radius)

    if threats.empty:
        st.info(f"No branches found for '{target_bank}'.")
    else:
        # Summary
        threat_counts = threats["threat_level"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Branches Analyzed", len(threats))
        c2.metric("Very High Threat", int(threat_counts.get("Very High", 0)))
        c3.metric("High Threat", int(threat_counts.get("High", 0)))
        c4.metric("Avg Competitors", f"{threats['competitors_within_radius'].mean():.1f}")

        # Map
        valid_threats = threats.dropna(subset=["latitude", "longitude"])
        if not valid_threats.empty:
            m = folium.Map(location=[valid_threats["latitude"].median(), valid_threats["longitude"].median()], zoom_start=9)
            color_map = {"Very High": "darkred", "High": "red", "Medium": "orange", "Low": "green"}
            for _, r in valid_threats.iterrows():
                level = r.get("threat_level", "Low")
                folium.CircleMarker(
                    [r["latitude"], r["longitude"]], radius=6,
                    color=color_map.get(level, "green"), fill=True, fill_opacity=0.8,
                    popup=f"<b>{r.get('branch_name', '')}</b><br>Competitors: {r['competitors_within_radius']}<br>Threat: {level}",
                ).add_to(m)
            st_folium(m, width=None, height=500, returned_objects=[])

        # Threat distribution
        fig = px.pie(values=threat_counts.values, names=threat_counts.index, title="Threat Level Distribution",
                     color_discrete_map={"Very High": "#8B0000", "High": "#FF0000", "Medium": "#FFA500", "Low": "#008000"})
        st.plotly_chart(fig, use_container_width=True)

        # Histogram
        fig2 = px.histogram(threats, x="competitors_within_radius", nbins=20,
                           title=f"Competitors Within {radius} Miles",
                           labels={"competitors_within_radius": "Number of Competitors"})
        st.plotly_chart(fig2, use_container_width=True)

        # Most threatened branches
        st.subheader("Most Threatened Branches")
        display_cols = [c for c in ["branch_name", "city", "county", "competitors_within_radius", "threat_level"] if c in threats.columns]
        st.dataframe(threats.nlargest(15, "competitors_within_radius")[display_cols], hide_index=True, use_container_width=True)

        export_button(threats, "competitive_threats.csv")


# ── Tab 5: Market Share ─────────────────────────────────────────────────
with tab5:
    st.subheader("Market Share by County")
    render_analysis_help(
        "Market Share",
        "Compares branch share and deposit share for the target bank across counties.",
        how_to_read=[
            "Deposit share above branch share can suggest stronger productivity per location.",
        ],
        limits=[
            "Share comparisons do not directly capture profitability or customer mix.",
        ],
    )

    source_df = sod if not sod.empty else branches
    ms = market_share_by_county(source_df, target_bank)

    if ms.empty:
        st.info("Not enough data for market share analysis.")
    else:
        # Summary
        present_counties = ms[ms["target_branches"] > 0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Counties with Presence", f"{len(present_counties)} / {len(ms)}")
        c2.metric("Avg Branch Share", f"{present_counties['branch_market_share'].mean():.1f}%" if not present_counties.empty else "0%")
        c3.metric("Avg Deposit Share", f"{present_counties['deposit_market_share'].mean():.1f}%" if not present_counties.empty else "0%")

        if not present_counties.empty:
            # Market share chart
            top_ms = present_counties.nlargest(15, "total_branches")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=top_ms["county"], y=top_ms["branch_market_share"], name="Branch Share %"))
            fig.add_trace(go.Bar(x=top_ms["county"], y=top_ms["deposit_market_share"], name="Deposit Share %"))
            fig.update_layout(barmode="group", xaxis_tickangle=-45, title="Market Share: Branch vs Deposit (Top 15 Counties)")
            st.plotly_chart(fig, use_container_width=True)

            # Scatter: branch vs deposit share
            fig2 = px.scatter(
                present_counties, x="branch_market_share", y="deposit_market_share",
                size="total_branches", hover_name="county",
                title="Branch Share vs Deposit Share",
                labels={"branch_market_share": "Branch Market Share (%)", "deposit_market_share": "Deposit Market Share (%)"},
            )
            fig2.add_trace(go.Scatter(
                x=[0, 100], y=[0, 100], mode="lines",
                name="Equal Share", line=dict(dash="dash", color="gray"),
            ))
            st.plotly_chart(fig2, use_container_width=True)

        # Full table
        display_cols = [c for c in ["county", "total_branches", "target_branches", "branch_market_share",
                                    "total_market_deposits", "target_deposits", "deposit_market_share"] if c in ms.columns]
        display = ms[display_cols].copy()
        if "total_market_deposits" in display.columns:
            display["total_market_deposits"] = display["total_market_deposits"].apply(lambda x: f"${x/1e6:.0f}M" if x > 0 else "$0")
        if "target_deposits" in display.columns:
            display["target_deposits"] = display["target_deposits"].apply(lambda x: f"${x/1e6:.0f}M" if x > 0 else "$0")
        st.dataframe(display.head(25), hide_index=True, use_container_width=True)

        export_button(ms, "market_share.csv")
