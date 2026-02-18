"""Page 5: Market-Specific Performance & Cluster Analysis."""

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

setup_page("Performance Clusters")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">Branch Performance & Cluster Analysis</p>', unsafe_allow_html=True)
st.caption(f"Target: **{cfg['target_bank']}** | State: **{cfg['state']}**")

st.markdown("""
**Goal**: Analyse branch performance against market-adjusted expectations and identify
geographic clusters for optimisation.

**Approach**:
1. **Market baseline**: Expected deposits = f(trade-area demographics, competition, age).
2. **Residual**: Actual - Expected. Positive = outperformance (execution). Negative = underperformance.
3. **Clustering**: DBSCAN on haversine distance to group nearby branches.
4. **Cluster roles**: Redundant (tight overlap), Defend (strong), At Risk (weak), Hold.
""")

from branch_hub.models.performance import PerformanceModel
from branch_hub.analysis.distance_benchmark import (
    get_market_options,
    build_branch_distance_benchmark,
    pairwise_distance_matrix,
    format_miles,
    distance_insights,
)

branches = data["branches"]
sod = data.get("sod_filtered", data.get("sod", pd.DataFrame()))
demographics = data["demographics"]

# --- Run analysis ---
cluster_radius = st.slider("Cluster radius (miles)", 1.0, 10.0, 3.0, 0.5)

if st.button("Run Performance Analysis", type="primary"):
    with st.spinner("Analysing performance and clustering branches..."):
        model = PerformanceModel(branches, sod, demographics, cfg["target_bank"], cfg["ta_radius"])
        result = model.analyze(cluster_radius_miles=cluster_radius)
        st.session_state["perf_result"] = result

if "perf_result" not in st.session_state:
    st.info("Click 'Run Performance Analysis' to begin.")
    st.stop()

result = st.session_state["perf_result"]
branch_df = result["branches"]
cluster_df = result["clusters"]
posture = result["market_posture"]

if branch_df.empty:
    st.warning(f"No branches found for {cfg['target_bank']}")
    st.stop()

# --- Market posture ---
st.markdown("---")
render_analysis_help(
    "Market Posture",
    "Summarizes the overall strategic stance based on branch residual performance and cluster structure.",
    how_to_read=[
        "Posture combines branch-level performance with overlap/redundancy signals.",
    ],
    limits=[
        "Posture is a directional summary and should be validated with local operating context.",
    ],
)
posture_colors = {"Grow": "green", "Defend": "blue", "Hold": "gray",
                  "Optimize": "orange", "Exit / Restructure": "red"}
color = posture_colors.get(posture, "gray")
st.markdown(f"""
<div style="background-color: {color}; color: white; padding: 1.5rem; border-radius: 8px;
     text-align: center; font-size: 1.5rem; font-weight: bold;">
Market Posture: {posture}
</div>
""", unsafe_allow_html=True)

# --- Branch-level performance ---
st.markdown("---")
st.subheader("Branch Performance vs Market Expectations")
render_analysis_help(
    "Branch Residual Performance",
    "Compares actual deposits to market-adjusted expected deposits for each branch.",
    how_to_read=[
        "Positive residuals indicate relative outperformance.",
        "Persistent negative residuals suggest execution or format issues.",
    ],
    limits=[
        "Residuals reflect model assumptions and available features.",
    ],
)

c1, c2, c3 = st.columns(3)
c1.metric("Total Branches", len(branch_df))
if "residual_pct" in branch_df.columns:
    avg_res = branch_df["residual_pct"].mean()
    c2.metric("Avg Residual %", f"{avg_res:+.1f}%" if not np.isnan(avg_res) else "N/A")
    outperformers = (branch_df["residual_pct"] > 0).sum()
    c3.metric("Outperformers", f"{outperformers} / {len(branch_df)}")

# Residual distribution
if "residual_pct" in branch_df.columns and branch_df["residual_pct"].notna().sum() > 0:
    fig = px.histogram(
        branch_df.dropna(subset=["residual_pct"]),
        x="residual_pct", nbins=20,
        title="Distribution of Performance Residuals (Actual vs Expected)",
        labels={"residual_pct": "Residual % (positive = outperformance)"},
    )
    fig.add_vline(x=0, line_dash="dash", line_color="red")
    st.plotly_chart(fig, use_container_width=True)

# Branch table
display_cols = [c for c in [
    "branch_name", "city", "county", "deposits", "expected_deposits",
    "residual", "residual_pct", "nearest_peer_miles", "cluster_id",
] if c in branch_df.columns]
display = branch_df[display_cols].copy()
if "deposits" in display.columns:
    display["deposits"] = display["deposits"].apply(lambda x: f"${x/1e6:.1f}M" if pd.notna(x) else "N/A")
if "expected_deposits" in display.columns:
    display["expected_deposits"] = display["expected_deposits"].apply(lambda x: f"${x/1e6:.1f}M" if pd.notna(x) else "N/A")
if "residual" in display.columns:
    display["residual"] = display["residual"].apply(lambda x: f"${x/1e6:+.1f}M" if pd.notna(x) else "N/A")
if "nearest_peer_miles" in display.columns:
    display["nearest_peer_miles"] = display["nearest_peer_miles"].apply(
        lambda x: f"{x:.2f} mi" if pd.notna(x) else "N/A"
    )
st.dataframe(display, hide_index=True, use_container_width=True)
export_button(branch_df, "performance_branches.csv", "Export Branch Performance")

# --- Cluster analysis ---
st.markdown("---")
st.subheader("Geographic Clusters")
render_analysis_help(
    "Geographic Cluster Analysis",
    "Groups nearby branches to identify compact clusters, overlap, and role-based actions.",
    how_to_read=[
        "Dense clusters with weak residuals often point to optimization opportunities.",
        "Strong clusters can indicate defendable core markets.",
    ],
    limits=[
        "Distance-based clustering is geometric and does not directly model road network frictions.",
    ],
)

if not cluster_df.empty:
    st.markdown(f"**{len(cluster_df)} clusters** identified at {cluster_radius} mile radius.")

    # Role distribution
    role_counts = cluster_df["role"].value_counts()
    fig = px.pie(values=role_counts.values, names=role_counts.index, title="Cluster Roles")
    st.plotly_chart(fig, use_container_width=True)

    # Cluster table
    cluster_display = cluster_df.copy()
    if "total_deposits" in cluster_display.columns:
        cluster_display["total_deposits"] = cluster_display["total_deposits"].apply(
            lambda x: f"${x/1e6:.1f}M" if pd.notna(x) else "N/A"
        )
    st.dataframe(cluster_display, hide_index=True, use_container_width=True)
    export_button(cluster_df, "performance_clusters.csv", "Export Clusters")

    # Cluster map
    st.subheader("Cluster Map")
    valid = branch_df.dropna(subset=["latitude", "longitude"])
    if not valid.empty:
        m = folium.Map(
            location=[valid["latitude"].median(), valid["longitude"].median()],
            zoom_start=9,
        )
        # Color by cluster
        unique_clusters = valid["cluster_id"].unique() if "cluster_id" in valid.columns else []
        colors = ["red", "blue", "green", "purple", "orange", "darkred", "cadetblue",
                  "darkgreen", "darkpurple", "pink", "lightblue", "lightgreen"]

        for _, r in valid.iterrows():
            cid = int(r.get("cluster_id", 0))
            color = colors[cid % len(colors)]
            residual_str = f"<br>Residual: {r.get('residual_pct', 'N/A'):.1f}%" if pd.notna(r.get("residual_pct")) else ""
            folium.CircleMarker(
                [r["latitude"], r["longitude"]], radius=7,
                color=color, fill=True, fillColor=color, fillOpacity=0.7,
                popup=f"{r.get('branch_name','')}<br>Cluster {cid}{residual_str}",
            ).add_to(m)

        # Cluster centers
        if not cluster_df.empty and "center_lat" in cluster_df.columns:
            for _, cl in cluster_df.iterrows():
                if pd.notna(cl.get("center_lat")):
                    folium.Marker(
                        [cl["center_lat"], cl["center_lon"]],
                        icon=folium.DivIcon(html=f'<div style="font-size:10pt;font-weight:bold;color:black">C{int(cl["cluster_id"])}</div>'),
                    ).add_to(m)

        st_folium(m, width=None, height=500, returned_objects=[])

    # Cluster recommendations
    st.markdown("---")
    st.subheader("Cluster Recommendations")
    render_analysis_help(
        "Cluster-Level Recommendations",
        "Provides role-based action guidance derived from cluster compactness and performance.",
        how_to_read=[
            "Treat recommendations as prioritization cues before branch-level due diligence.",
        ],
        limits=[
            "Recommendations are rules-based and should be reviewed with market intelligence.",
        ],
    )
    for _, cl in cluster_df.iterrows():
        role_emoji = {"Redundant": "🔴", "Defend": "🟢", "At Risk": "🟡", "Hold": "⚪"}.get(cl["role"], "⚪")
        st.markdown(f"""
**{role_emoji} Cluster {int(cl['cluster_id'])}** — {cl['role']} ({int(cl['n_branches'])} branches)
> {cl['recommendation']}
""")
else:
    st.info("No clusters identified at current radius.")

# --- Distance diagnostics (methodologically aligned with Brownfield) ---
st.markdown("---")
st.subheader("Distance Matrix & Proximity Diagnostics")
render_analysis_help(
    "Distance Diagnostics",
    "Uses the same county-vs-statewide distance benchmark methodology as Brownfield.",
    how_to_read=[
        "Target nearest-own distance: internal density and overlap pressure.",
        "Competitor nearest-own distance: local competitor network saturation.",
        "Target-to-competitor nearest distance: direct competitive proximity.",
    ],
    limits=[
        "Distances are haversine and do not model drive-time barriers.",
        "Matrix is capped for readability on large branch counts.",
    ],
)

market_options = get_market_options(branches, cfg["target_bank"], market_col="county")
if not market_options:
    st.info("No geocoded target bank branches available for distance diagnostics.")
else:
    selected_market = st.selectbox("Select market (county)", market_options, key="perf_distance_market")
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
        export_button(matrix_export, "performance_distance_matrix.csv", "Export Distance Matrix")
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
