"""Page 2: Greenfield Model - Recommend new branch locations + backtest."""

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
from backtest_controls import render_greenfield_cutoff

from shared_components import (
    setup_page,
    require_data,
    get_data,
    get_cfg,
    export_button,
    render_analysis_help,
)

setup_page("Greenfield Openings")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">Greenfield Model: New Branch Openings</p>', unsafe_allow_html=True)
st.caption(f"Target: **{cfg['target_bank']}** | State: **{cfg['state']}**")

st.markdown("""
**Goal**: Recommend specific locations for new branches and backtest against actual openings.

**Inputs**: FDIC branch locations, SOD deposits, Census demographics, trade-area features.

**Assumptions**: Steady-state deposits predicted by GBM on trade-area features. Cannibalization
estimated via Huff gravity model with distance decay = 2.0. Trade-area radius configurable (default 3 mi).
""")

branches = data["branches"]
sod = data.get("sod_filtered", data.get("sod", pd.DataFrame()))
demographics = data["demographics"]

from branch_hub.models.greenfield import GreenfieldModel
from branch_hub.backtests.greenfield_backtest import run_greenfield_backtest

# --- Train model ---
st.markdown("---")
st.subheader("1. Train Deposit Prediction Model")
render_analysis_help(
    "Greenfield Model Training",
    "Fits a deposit-prediction model using existing branch trade-area features.",
    how_to_read=[
        "Training R² is in-sample fit quality; higher means the model captures more variance.",
        "Feature importance indicates directional drivers, not causality.",
    ],
    limits=[
        "In-sample R² can overstate generalization; use backtest results for reality checks.",
    ],
)

if st.button("Train Model", type="primary"):
    with st.spinner("Training greenfield model..."):
        model = GreenfieldModel(
            branches, sod, demographics,
            cfg["target_bank"], cfg["ta_radius"],
        )
        result = model.train()
        st.session_state["gf_model"] = model
        st.session_state["gf_train"] = result

if "gf_train" in st.session_state:
    result = st.session_state["gf_train"]
    if "error" in result:
        st.error(result["error"])
    else:
        c1, c2 = st.columns(2)
        c1.metric("Training R²", f"{result['r2']:.3f}")
        c2.metric("Training Samples", f"{result['n_train']:,}")

        # Feature importance chart
        imp = result.get("importances", {})
        if imp:
            imp_df = pd.DataFrame(sorted(imp.items(), key=lambda x: -x[1]), columns=["Feature", "Importance"])
            imp_sum = float(imp_df["Importance"].sum()) if not imp_df.empty else 0.0
            if imp_sum > 0:
                imp_df["Importance"] = imp_df["Importance"] / imp_sum
            fig = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance (Relative, 0-1)",
                labels={"Importance": "Relative Importance", "Feature": "Model Feature"},
            )
            fig.update_xaxes(range=[0, 1], tickformat=".2f")
            st.plotly_chart(fig, use_container_width=True)

# --- Generate & score candidates ---
st.markdown("---")
st.subheader("2. Generate & Rank Candidate Sites")
render_analysis_help(
    "Candidate Generation and Ranking",
    "Builds a candidate grid, scores each site, estimates cannibalization, and ranks by net incremental deposits.",
    how_to_read=[
        "Focus on `Net Incremental` rather than gross expected deposits.",
        "Use TA population/income and competitor count to sanity-check high-ranked recommendations.",
    ],
    limits=[
        "Cannibalization is modeled with a simplified gravity approximation.",
    ],
)

if "gf_model" in st.session_state:
    model = st.session_state["gf_model"]

    c1, c2, c3 = st.columns(3)
    with c1:
        lats = branches["latitude"].dropna()
        lat_lo, lat_hi = float(lats.quantile(0.01)), float(lats.quantile(0.99))
        lat_center = float(lats.median())
        lat_range = st.slider("Lat range", lat_lo - 0.2, lat_hi + 0.2,
                              (lat_center - 0.3, lat_center + 0.3))
    with c2:
        lons = branches["longitude"].dropna()
        lon_lo, lon_hi = float(lons.quantile(0.01)), float(lons.quantile(0.99))
        lon_center = float(lons.median())
        lon_range = st.slider("Lon range", lon_lo - 0.2, lon_hi + 0.2,
                              (lon_center - 0.3, lon_center + 0.3))
    with c3:
        min_pop = st.number_input("Minimum Trade-Area Population", 0, 500000, 10000, 5000)

    if st.button("Generate Candidates"):
        with st.spinner("Generating and scoring candidates..."):
            candidates = model.generate_candidates(
                lat_range[0], lat_range[1], lon_range[0], lon_range[1],
                min_population=min_pop,
                min_distance_own=cfg["min_distance"],
                max_candidates=300,
            )
            if candidates.empty:
                st.warning("No viable candidates found. Try expanding the area or lowering filters.")
                relaxed = model.generate_candidates(
                    lat_range[0], lat_range[1], lon_range[0], lon_range[1],
                    min_population=0,
                    min_distance_own=cfg["min_distance"],
                    max_candidates=300,
                )
                if relaxed.empty:
                    st.caption(
                        "Diagnostic: no candidates remain after distance and grid screening in the selected area."
                    )
                else:
                    st.caption(
                        f"Diagnostic: {len(relaxed):,} candidates are available when population filter is 0. "
                        "Current population threshold appears restrictive for this geography/data slice."
                    )
            else:
                scored = model.score_candidates(candidates)
                st.session_state["gf_scored"] = scored

    if "gf_scored" in st.session_state:
        scored = st.session_state["gf_scored"]
        top = scored.head(cfg["top_n"])

        st.markdown(f"**Top {len(top)} Recommended Sites**")

        display = top[["rank", "latitude", "longitude",
                       "expected_deposits_yr5", "cannibalization", "net_incremental",
                       "ta_population", "ta_median_income", "ta_competitor_count", "top_drivers"]].copy()
        display["expected_deposits_yr5"] = display["expected_deposits_yr5"].apply(lambda x: f"${x/1e6:.1f}M")
        display["cannibalization"] = display["cannibalization"].apply(lambda x: f"${x/1e6:.1f}M")
        display["net_incremental"] = display["net_incremental"].apply(lambda x: f"${x/1e6:.1f}M")
        display["ta_population"] = display["ta_population"].apply(lambda x: f"{x/1000:.0f}K")
        display["ta_median_income"] = display["ta_median_income"].apply(lambda x: f"${x/1000:.0f}K")
        display.columns = ["Rank", "Lat", "Lon", "Expected Yr5", "Cannibalization",
                           "Net Incremental", "TA Population", "TA Income", "Competitors", "Top Drivers"]
        st.dataframe(display, hide_index=True, use_container_width=True)
        export_button(scored, "greenfield_candidates.csv", "Export All Candidates")

        # Map
        st.subheader("Candidate Map")
        m = folium.Map(location=[top["latitude"].median(), top["longitude"].median()], zoom_start=10)

        # Existing target bank branches
        own = branches[branches["institution_name"].str.contains(cfg["target_bank"], case=False, na=False)]
        own_valid = own.dropna(subset=["latitude", "longitude"])
        for _, r in own_valid.iterrows():
            folium.CircleMarker(
                [r["latitude"], r["longitude"]], radius=5,
                color="blue", fill=True, popup=f"Existing: {r.get('branch_name','')}",
            ).add_to(m)

        # Candidates
        for _, r in top.iterrows():
            folium.CircleMarker(
                [r["latitude"], r["longitude"]], radius=8,
                color="green", fill=True, fillColor="green", fillOpacity=0.7,
                popup=f"Rank {r['rank']}<br>Net: ${r['net_incremental']/1e6:.1f}M",
            ).add_to(m)

        st_folium(m, width=None, height=500, returned_objects=[])

# --- Backtest ---
st.markdown("---")
st.subheader("3. Backtest: Model vs Actual Openings")
render_analysis_help(
    "Greenfield Backtest",
    "Tests whether top-ranked recommendations would have matched actual branch openings after the as-of date.",
    how_to_read=[
        "Hit Rate reflects recommendation precision.",
        "Recall reflects how many actual openings were captured.",
        "Lift vs Random shows incremental value over naive site selection.",
    ],
    limits=[
        "Backtest uses available historical snapshots and spatial matching radius assumptions.",
        "The cutoff filters branch establishment dates; it does not automatically reconstruct historical deposits or demographics. Later source vintages may introduce look-ahead bias.",
    ],
)

cutoff = render_greenfield_cutoff()
st.markdown(
    f"**Comparison:** Recommendations from the pre-{cutoff:%d %b %Y} branch network "
    f"vs. recorded openings by **{cfg['target_bank']}** from that date onward. "
    "Uses the loaded deposit and demographic data; see limitations above."
)
backtest_context = (cutoff.isoformat(), cfg["state"], cfg["target_bank"], cfg["top_n"], cfg["ta_radius"], data.get("sod_year"))
if st.session_state.get("gf_backtest_context") != backtest_context:
    st.session_state.pop("gf_backtest", None)

if st.button("Run Backtest"):
    with st.spinner("Running greenfield backtest..."):
        bt = run_greenfield_backtest(
            branches, sod, demographics,
            cfg["target_bank"],
            as_of_date=cutoff,
            top_n=cfg["top_n"],
            match_radius_miles=3.0,
            trade_area_radius=cfg["ta_radius"],
        )
        st.session_state["gf_backtest"] = bt
        st.session_state["gf_backtest_context"] = backtest_context

if "gf_backtest" in st.session_state:
    bt = st.session_state["gf_backtest"]
    if bt["status"] != "success":
        st.warning(bt.get("message", "Backtest could not run"))
    else:
        met = bt["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hit Rate", f"{met['hit_rate']:.1%}")
        c2.metric("Recall", f"{met['recall']:.1%}")
        c3.metric("Avg Dist to Hit", f"{met['mean_distance_to_hit']:.1f} mi" if not np.isnan(met['mean_distance_to_hit']) else "N/A")
        c4.metric("Lift vs Random", f"{met.get('lift_vs_random', 0):.1f}x" if not np.isnan(met.get('lift_vs_random', 0)) else "N/A")
        if bt.get("metric_level") == "county":
            st.caption(
                "KPI cards use county-level matching (recommended county vs actual opening county). "
                "Coordinate-level diagnostics are available below."
            )

        st.markdown(f"**{bt['n_actual']}** actual openings found since {bt['as_of_date']}.")

        if bt.get("metrics_point") and bt.get("metrics_county"):
            with st.expander("Show coordinate vs county metric diagnostics"):
                diag = pd.DataFrame(
                    [
                        {
                            "Matching Level": "County",
                            "Hit Rate": bt["metrics_county"].get("hit_rate", np.nan),
                            "Recall": bt["metrics_county"].get("recall", np.nan),
                            "Avg Dist to Hit (mi)": bt["metrics_county"].get("mean_distance_to_hit", np.nan),
                            "Lift vs Random": bt["metrics_county"].get("lift_vs_random", np.nan),
                            "Matched Counties": bt["metrics_county"].get("matched_counties", np.nan),
                        },
                        {
                            "Matching Level": "Coordinate (radius)",
                            "Hit Rate": bt["metrics_point"].get("hit_rate", np.nan),
                            "Recall": bt["metrics_point"].get("recall", np.nan),
                            "Avg Dist to Hit (mi)": bt["metrics_point"].get("mean_distance_to_hit", np.nan),
                            "Lift vs Random": bt["metrics_point"].get("lift_vs_random", np.nan),
                            "Matched Counties": np.nan,
                        },
                    ]
                )
                st.dataframe(diag, width="stretch")

        # Map: recommended vs actual
        recs = bt["recommendations"]
        actuals = bt["actual_openings"]
        if not recs.empty and not actuals.empty:
            m = folium.Map(
                location=[actuals["latitude"].median(), actuals["longitude"].median()],
                zoom_start=9,
            )
            for _, r in recs.iterrows():
                folium.CircleMarker(
                    [r["latitude"], r["longitude"]], radius=7,
                    color="green", fill=True, popup=f"Recommended #{r['rank']}",
                ).add_to(m)
            for _, r in actuals.iterrows():
                folium.Marker(
                    [r["latitude"], r["longitude"]],
                    popup=f"Actual: {r.get('branch_name','')}",
                    icon=folium.Icon(color="red", icon="star"),
                ).add_to(m)
            st_folium(m, width=None, height=450, returned_objects=[])
            st.caption("Green = recommended, Red star = actual opening")
