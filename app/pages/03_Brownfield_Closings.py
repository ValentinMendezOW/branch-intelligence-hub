"""Page 3: Brownfield Model - Closings, Relocations, Reformats."""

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

from shared_components import (
    setup_page,
    require_data,
    get_data,
    get_cfg,
    export_button,
    render_analysis_help,
)
from branch_hub.analysis.distance_benchmark import (
    get_market_options,
    build_branch_distance_benchmark,
    pairwise_distance_matrix,
    format_miles,
    distance_insights,
)

setup_page("Brownfield Closings & Relocations")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">Brownfield Model: Closings & Relocations</p>', unsafe_allow_html=True)
st.caption(f"Target: **{cfg['target_bank']}** | State: **{cfg['state']}**")

st.markdown("""
**Goal**: Recommend which branches to close, relocate, or reformat while minimising customer impact.

**Scoring**:
- **Value Score**: Market-adjusted deposit residual (actual vs expected).
- **Coverage Importance**: Trade-area population served.
- **Overlap Score**: Proximity to other own branches (cannibalization risk).

**Actions**: Close (low value + low coverage + high overlap) | Relocate (high overlap but decent performance) | Reformat (underperforming but critical coverage) | Keep.
""")

from branch_hub.models.brownfield import BrownfieldModel

branches = data["branches"]
sod = data.get("sod_filtered", data.get("sod", pd.DataFrame()))
demographics = data["demographics"]

# --- Run analysis ---
if st.button("Run Brownfield Analysis", type="primary"):
    with st.spinner("Analyzing branch network..."):
        model = BrownfieldModel(branches, sod, demographics, cfg["target_bank"], cfg["ta_radius"])
        result = model.analyze()
        st.session_state["bf_result"] = result
        st.session_state["bf_model"] = model

if "bf_result" not in st.session_state:
    st.info("Click 'Run Brownfield Analysis' to evaluate your branch network.")
    st.stop()

result = st.session_state["bf_result"]
if result.empty:
    st.warning(f"No branches found for {cfg['target_bank']}")
    st.stop()

# --- Summary metrics ---
st.markdown("---")
st.subheader("Network Summary")
render_analysis_help(
    "Network Summary",
    "Summarizes recommended actions across the full target bank branch network in the selected state.",
    how_to_read=[
        "Use the action mix as a quick estimate of optimization intensity.",
        "Combine with scenario metrics to evaluate financial impact and retention trade-offs.",
    ],
    limits=[
        "Actions are rules-based and should be reviewed with local market context before execution.",
    ],
)

action_counts = result["recommended_action"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Branches", len(result))
c2.metric("Keep", int(action_counts.get("Keep", 0)))
c3.metric("Close", int(action_counts.get("Close", 0)))
c4.metric("Relocate / Reformat", int(action_counts.get("Relocate", 0) + action_counts.get("Reformat", 0)))

# Action distribution
fig = px.pie(values=action_counts.values, names=action_counts.index, title="Recommended Actions")
st.plotly_chart(fig, use_container_width=True)

# --- Detailed table ---
st.markdown("---")
st.subheader("Branch-Level Recommendations")
render_analysis_help(
    "Branch-Level Recommendations",
    "Shows each branch's value, coverage, overlap, and recommended action with rationale.",
    how_to_read=[
        "Low value + low coverage + high overlap are strongest closure candidates.",
        "Relocate/Reformat suggestions indicate branches where footprint or format may be the issue, not demand.",
    ],
    limits=[
        "Scores are relative to current in-state branch set and available covariates.",
    ],
)

display_cols = [c for c in [
    "branch_name", "city", "county", "deposits",
    "value_score", "coverage_importance", "overlap_score",
    "nearest_own_distance_miles", "recommended_action", "action_rationale",
] if c in result.columns]

display = result.copy()
if "deposits" in display.columns:
    display["__deposits_sort"] = pd.to_numeric(display["deposits"], errors="coerce").fillna(-1)
    display = display.sort_values("__deposits_sort", ascending=False).drop(columns=["__deposits_sort"])
    display["deposits"] = pd.to_numeric(display["deposits"], errors="coerce") / 1e6
display = display[display_cols].copy()
display = display.rename(columns={
    "branch_name": "Branch",
    "city": "City",
    "county": "County",
    "deposits": "Deposits",
    "value_score": "Value Score",
    "coverage_importance": "Coverage Importance",
    "overlap_score": "Overlap Score",
    "nearest_own_distance_miles": "Nearest Own Branch (miles)",
    "recommended_action": "Recommended Action",
    "action_rationale": "Action Rationale",
})

st.dataframe(
    display,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Deposits": st.column_config.NumberColumn(format="$%.2fM"),
        "Value Score": st.column_config.NumberColumn(format="%.2f"),
        "Coverage Importance": st.column_config.NumberColumn(format="%.2f"),
        "Overlap Score": st.column_config.NumberColumn(format="%.2f"),
        "Nearest Own Branch (miles)": st.column_config.NumberColumn(format="%.2f"),
    },
)
export_button(result, "brownfield_recommendations.csv", "Export Recommendations")

# --- Map ---
st.markdown("---")
st.subheader("Branch Action Map")
render_analysis_help(
    "Branch Action Map",
    "Maps recommended actions to reveal geographic clusters of closures, relocations, and keeps.",
    how_to_read=[
        "Tight concentrations of close/relocate points indicate overlap-heavy pockets.",
    ],
    limits=[
        "Map depicts straight-line branch positions; it does not account for drive-time barriers.",
    ],
)

map_data = result.dropna(subset=["branch_name"])
if "latitude" in branches.columns:
    # Merge lat/lon back if not in result
    if "latitude" not in result.columns:
        target = branches[
            branches["institution_name"].str.contains(cfg["target_bank"], case=False, na=False)
        ][["branch_name", "latitude", "longitude"]]
        map_data = result.merge(target, on="branch_name", how="left")
    else:
        map_data = result

    valid_map = map_data.dropna(subset=["latitude", "longitude"])
    if not valid_map.empty:
        m = folium.Map(
            location=[valid_map["latitude"].median(), valid_map["longitude"].median()],
            zoom_start=9,
        )
        action_colors = {"Close": "red", "Relocate": "orange", "Reformat": "purple", "Keep": "green"}
        for _, r in valid_map.iterrows():
            color = action_colors.get(r.get("recommended_action", "Keep"), "gray")
            folium.CircleMarker(
                [r["latitude"], r["longitude"]], radius=7,
                color=color, fill=True, fillColor=color, fillOpacity=0.7,
                popup=f"{r['branch_name']}<br>{r.get('recommended_action','')}<br>{r.get('action_rationale','')}",
            ).add_to(m)
        st_folium(m, width=None, height=500, returned_objects=[])
        st.caption("Red=Close, Orange=Relocate, Purple=Reformat, Green=Keep")

# --- Distance diagnostics ---
st.markdown("---")
st.subheader("Distance Matrix & Proximity Diagnostics")
render_analysis_help(
    "Distance Diagnostics",
    "Benchmarks branch spacing and competitive proximity for a selected county market versus statewide patterns.",
    how_to_read=[
        "Target nearest-own distance: internal network density / overlap.",
        "Competitor nearest-own distance: local competitor saturation.",
        "Target-to-competitor nearest distance: direct competitive pressure.",
    ],
    limits=[
        "Market comparison here is county vs statewide, based on available loaded state data.",
        "Distances use haversine (straight-line), not drive-time.",
    ],
)

market_options = get_market_options(branches, cfg["target_bank"], market_col="county")
if not market_options:
    st.info("No geocoded target bank branches available for distance diagnostics.")
else:
    selected_market = st.selectbox("Select market (county)", market_options, key="bf_distance_market")
    bench = build_branch_distance_benchmark(
        branches,
        cfg["target_bank"],
        selected_market=selected_market,
        market_col="county",
    )

    d1, d2, d3 = st.columns(3)
    d1.metric("Target nearest-own (market)", format_miles(bench["own_market_mean"]))
    d2.metric("Target nearest-own (statewide)", format_miles(bench["own_all_mean"]))
    d3.metric("Target to competitor (market)", format_miles(bench["tgt_comp_market_mean"]))

    d4, d5, d6 = st.columns(3)
    d4.metric("Competitor nearest-own (market)", format_miles(bench["comp_market_mean"]))
    d5.metric("Competitor nearest-own (statewide)", format_miles(bench["comp_all_mean"]))
    d6.metric("Target to competitor (statewide)", format_miles(bench["tgt_comp_all_mean"]))

    spacing_df = pd.DataFrame({
        "distance_miles": np.concatenate([
            bench["own_nearest_market"].values if not bench["own_nearest_market"].empty else np.array([]),
            bench["own_nearest_all"].values if not bench["own_nearest_all"].empty else np.array([]),
            bench["comp_nearest_market"].values if not bench["comp_nearest_market"].empty else np.array([]),
            bench["comp_nearest_all"].values if not bench["comp_nearest_all"].empty else np.array([]),
        ]),
        "series": (
            ["Target: market nearest-own"] * len(bench["own_nearest_market"])
            + ["Target: statewide nearest-own"] * len(bench["own_nearest_all"])
            + ["Competitors: market nearest-own"] * len(bench["comp_nearest_market"])
            + ["Competitors: statewide nearest-own"] * len(bench["comp_nearest_all"])
        ),
    })
    if not spacing_df.empty:
        fig_spacing = px.histogram(
            spacing_df,
            x="distance_miles",
            color="series",
            barmode="overlay",
            opacity=0.55,
            nbins=35,
            title="Nearest-Neighbor Distance Distribution: Target vs Competitors",
            labels={"distance_miles": "Distance (miles)", "series": "Series"},
        )
        st.plotly_chart(fig_spacing, use_container_width=True)

    cross_df = pd.DataFrame({
        "distance_miles": np.concatenate([
            bench["tgt_comp_market"].values if not bench["tgt_comp_market"].empty else np.array([]),
            bench["tgt_comp_all"].values if not bench["tgt_comp_all"].empty else np.array([]),
        ]),
        "series": (
            ["Target->Competitor nearest (market)"] * len(bench["tgt_comp_market"])
            + ["Target->Competitor nearest (statewide)"] * len(bench["tgt_comp_all"])
        ),
    })
    if not cross_df.empty:
        fig_cross = px.histogram(
            cross_df,
            x="distance_miles",
            color="series",
            barmode="overlay",
            opacity=0.6,
            nbins=35,
            title="Target-to-Competitor Nearest Distance Distribution",
            labels={"distance_miles": "Distance (miles)", "series": "Series"},
        )
        st.plotly_chart(fig_cross, use_container_width=True)

    matrix_source = bench["target_market"] if len(bench["target_market"]) >= 2 else bench["target_geo"]
    matrix_scope = selected_market if len(bench["target_market"]) >= 2 else "statewide target network"
    matrix = pairwise_distance_matrix(matrix_source, label_col="branch_name", max_branches=35)
    if not matrix.empty:
        fig_matrix = px.imshow(
            matrix,
            color_continuous_scale="Blues",
            aspect="auto",
            title=f"Pairwise Distance Matrix ({matrix_scope})",
            labels={"color": "Miles"},
        )
        fig_matrix.update_layout(height=600)
        st.plotly_chart(fig_matrix, use_container_width=True)
        matrix_export = matrix.reset_index().rename(columns={"index": "branch"})
        export_button(matrix_export, "brownfield_distance_matrix.csv", "Export Distance Matrix")
    else:
        st.info("Need at least two geocoded target branches to build a distance matrix.")

    insights = distance_insights(
        bench["own_market_mean"],
        bench["own_all_mean"],
        bench["comp_market_mean"],
        bench["comp_all_mean"],
        bench["tgt_comp_market_mean"],
        bench["tgt_comp_all_mean"],
    )
    if insights:
        st.markdown("**Derived Insights**")
        for insight in insights:
            st.markdown(f"- {insight}")
    else:
        st.info("Not enough variation to derive stable proximity insights for this market.")

# --- Scenario comparison ---
st.markdown("---")
st.subheader("Scenario Comparison")
render_analysis_help(
    "Scenario Comparison",
    "Estimates network impact under model actions and optional manual overrides.",
    how_to_read=[
        "Use deposits retained and cost-savings proxy to compare candidate action plans.",
        "Overrides help test branch-by-branch exceptions before execution planning.",
    ],
    limits=[
        "Retention and savings are proxy estimates; branch P&L and migration analysis should follow.",
    ],
)

bf_model = st.session_state.get("bf_model")
if bf_model:
    baseline = bf_model.build_scenario(result, actions_override=None)

    st.markdown("**Baseline Scenario** (model recommendations as-is):")
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Branches to Close", baseline["close_count"])
    sc2.metric("Deposits at Risk", f"${baseline['deposits_at_risk']/1e6:.1f}M")
    sc3.metric("Est. Deposits Retained", f"${baseline['estimated_deposits_retained']/1e6:.1f}M")
    sc4.metric("Est. Cost Savings", f"${baseline['cost_savings_proxy']/1e6:.1f}M/yr")

    st.markdown("---")
    st.markdown("**Override Actions**: Use the table above to review, then manually override below:")
    override_branch = st.selectbox("Select branch to override", ["(none)"] + result["branch_name"].tolist())
    if override_branch != "(none)":
        new_action = st.selectbox("New action", ["Keep", "Close", "Relocate", "Reformat"])
        if st.button("Apply Override"):
            override_scenario = bf_model.build_scenario(result, {override_branch: new_action})
            st.json(override_scenario)
