"""Page 9: National strategy analysis with bank-specific insights."""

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
    get_cfg,
    render_analysis_help,
    load_all_national_data,
    get_national_data,
    export_button,
    render_sidebar,
    load_all_data,
    available_sod_years,
    render_data_notes,
)
from branch_hub.features.feature_builder import calculate_hhi
from branch_hub.analysis.distance_benchmark import (
    get_market_options,
    build_branch_distance_benchmark,
    pairwise_distance_matrix,
    format_miles,
    distance_insights,
)

setup_page("National Strategy Insights")
sidebar_cfg = render_sidebar()
if sidebar_cfg.get("load_clicked"):
    with st.spinner(f"Loading data for {sidebar_cfg['state']}..."):
        loaded = load_all_data(sidebar_cfg)
    st.sidebar.success(f"Loaded {len(loaded['branches']):,} branches")
cfg = get_cfg()

sidebar_target_bank = cfg.get("target_bank", st.session_state.get("sb_target_bank", "JPMorgan Chase Bank"))
state_context = cfg.get("state", st.session_state.get("sb_state", "N/A"))

st.markdown('<p class="main-header">National Strategy Insights</p>', unsafe_allow_html=True)
st.caption(
    f"Selected Bank (National Page): **{st.session_state.get('nat_target_bank', sidebar_target_bank)}** "
    f"| Sidebar State Context: **{state_context}**"
)


def _resolve_target_bank_name(options: list[str], preferred: str) -> str:
    if not options:
        return preferred
    if preferred in options:
        return preferred
    preferred_norm = (preferred or "").strip().lower()
    if preferred_norm:
        matches = [b for b in options if preferred_norm in b.lower()]
        if matches:
            return matches[0]
    return options[0]

render_analysis_help(
    "How This Page Works",
    "This page uses a separate national FDIC load path and does not reuse the state dataset.",
    how_to_read=[
        "Click `Load National Data` to fetch nationwide branches and SOD.",
        "Then review market-wide and selected-bank sections for strategy signals.",
    ],
    limits=[
        "National load can take longer than state load on first run; caching makes subsequent runs faster.",
    ],
)

year = st.selectbox("National SOD Year", available_sod_years(), index=0, key="nat_sod_year")
st.text_input(
    "National Page Target Bank (pre-load)",
    value=st.session_state.get("nat_target_bank", sidebar_target_bank),
    key="nat_target_bank_manual",
    help="Used by this page only. After national load, choose from the in-page bank selector.",
)
if st.button("Load National Data (This Page)", type="primary"):
    with st.spinner("Loading national FDIC branches and SOD data..."):
        nat = load_all_national_data(year=year)
    bank_options = sorted(nat["branches"]["institution_name"].dropna().astype(str).unique().tolist()) if not nat["branches"].empty else []
    st.session_state["nat_target_bank"] = _resolve_target_bank_name(
        bank_options,
        st.session_state.get("nat_target_bank_manual", sidebar_target_bank),
    )
    st.success(f"Loaded {len(nat['branches']):,} national branches and {len(nat['sod']):,} SOD records.")

nat_data = get_national_data()
render_data_notes()
if not nat_data:
    st.info("Click **Load National Data** to run national analyses.")
    st.stop()

branches = nat_data.get("branches", pd.DataFrame())
sod = nat_data.get("sod", pd.DataFrame())

if branches.empty or sod.empty:
    st.warning("National datasets are empty. Try reloading national data.")
    st.stop()

sod = sod.copy()
sod = sod[sod["deposits"].fillna(0) > 0]

bank_options = sorted(branches["institution_name"].dropna().astype(str).unique().tolist())
if bank_options:
    current_bank = _resolve_target_bank_name(
        bank_options,
        st.session_state.get("nat_target_bank", st.session_state.get("nat_target_bank_manual", sidebar_target_bank)),
    )
    if st.session_state.get("nat_target_bank") != current_bank:
        st.session_state["nat_target_bank"] = current_bank
    target_bank = st.selectbox(
        "National Target Bank",
        bank_options,
        index=bank_options.index(current_bank),
        key="nat_target_bank",
        help="This selector is specific to National Strategy Insights and is independent from sidebar target bank.",
    )
else:
    target_bank = st.session_state.get("nat_target_bank_manual", sidebar_target_bank)

# --- National snapshot ---
st.markdown("---")
st.subheader("National Snapshot")
render_analysis_help(
    "National Snapshot",
    "Summarizes overall U.S. branch footprint, deposits, and leading institutions.",
    how_to_read=[
        "Use this to calibrate market scale and concentration before bank-specific interpretation.",
    ],
    limits=[
        "Snapshot is structural and descriptive; it is not a forward forecast.",
    ],
)

total_branches = len(branches)
total_banks = branches["institution_name"].nunique()
total_states = branches["state_abbr"].nunique() if "state_abbr" in branches.columns else np.nan
total_deposits = sod["deposits"].sum()

m1, m2, m3, m4 = st.columns(4)
m1.metric("National Branches", f"{total_branches:,}")
m2.metric("National Banks", f"{total_banks:,}")
m3.metric("States Covered", f"{total_states:,}")
m4.metric("Total SOD Deposits", f"${total_deposits/1e12:.2f}T")

state_branch = branches.groupby("state_abbr").agg(
    branch_count=("institution_name", "count"),
    bank_count=("institution_name", "nunique"),
).reset_index()
state_dep = sod.groupby("state_abbr").agg(
    total_deposits=("deposits", "sum"),
    sod_branches=("office_number", "count"),
).reset_index()
state_summary = state_branch.merge(state_dep, on="state_abbr", how="left")

fig_map = px.choropleth(
    state_summary,
    locations="state_abbr",
    locationmode="USA-states",
    color="branch_count",
    scope="usa",
    color_continuous_scale="Tealgrn",
    title="Branch Footprint by State",
    labels={"branch_count": "Branches"},
)
st.plotly_chart(fig_map, use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    top_branch_banks = branches["institution_name"].value_counts().head(20).reset_index()
    top_branch_banks.columns = ["institution_name", "branch_count"]
    fig_top_b = px.bar(
        top_branch_banks,
        x="institution_name",
        y="branch_count",
        title="Top 20 Banks by Branch Count (National)",
        labels={"institution_name": "Bank", "branch_count": "Branches"},
    )
    fig_top_b.update_xaxes(tickangle=-45)
    st.plotly_chart(fig_top_b, use_container_width=True)
with c2:
    top_dep_banks = sod.groupby("institution_name")["deposits"].sum().nlargest(20).reset_index()
    fig_top_d = px.bar(
        top_dep_banks,
        x="institution_name",
        y="deposits",
        title="Top 20 Banks by Deposits (National)",
        labels={"institution_name": "Bank", "deposits": "Deposits ($)"},
    )
    fig_top_d.update_xaxes(tickangle=-45)
    fig_top_d.update_yaxes(tickprefix="$", separatethousands=True)
    st.plotly_chart(fig_top_d, use_container_width=True)

# --- Concentration ---
st.markdown("---")
st.subheader("National Concentration by State (HHI)")
render_analysis_help(
    "State HHI",
    "Computes state-level HHI from deposit shares to identify concentrated and fragmented banking markets.",
    how_to_read=[
        "HHI >= 2500 indicates highly concentrated states.",
        "HHI 1500-2500 indicates moderate concentration.",
    ],
    limits=[
        "HHI depends on available SOD deposit distributions and ignores non-branch channels.",
    ],
)

hhi_rows = []
for state_code, g in sod.groupby("state_abbr"):
    bank_deps = g.groupby("institution_name")["deposits"].sum()
    hhi_rows.append({
        "state_abbr": state_code,
        "hhi": calculate_hhi(bank_deps),
        "num_banks": int(g["institution_name"].nunique()),
        "num_branches": int(g["office_number"].nunique()),
        "total_deposits": float(g["deposits"].sum()),
    })
state_hhi = pd.DataFrame(hhi_rows)
if not state_hhi.empty:
    state_hhi["concentration_band"] = np.where(
        state_hhi["hhi"] >= 2500,
        "High",
        np.where(state_hhi["hhi"] >= 1500, "Moderate", "Low"),
    )
    hc1, hc2, hc3 = st.columns(3)
    hc1.metric("High Concentration States", int((state_hhi["concentration_band"] == "High").sum()))
    hc2.metric("Moderate Concentration States", int((state_hhi["concentration_band"] == "Moderate").sum()))
    hc3.metric("Median State HHI", f"{state_hhi['hhi'].median():.0f}")

    fig_hhi = px.choropleth(
        state_hhi,
        locations="state_abbr",
        locationmode="USA-states",
        color="hhi",
        scope="usa",
        color_continuous_scale="YlOrRd",
        title="State Deposit Concentration (HHI)",
    )
    st.plotly_chart(fig_hhi, use_container_width=True)

    hhi_table = state_hhi.sort_values("hhi", ascending=False).copy()
    hhi_table["total_deposits"] = hhi_table["total_deposits"].apply(lambda x: f"${x/1e9:.1f}B")
    st.dataframe(hhi_table.head(20), hide_index=True, use_container_width=True)
    export_button(state_hhi, "national_state_hhi.csv", "Export State HHI")

# --- Selected bank national profile ---
st.markdown("---")
st.subheader(f"Selected Bank National Profile: {target_bank}")
render_analysis_help(
    "Selected Bank Profile",
    "Benchmarks the selected bank's national footprint, share, and state-level penetration.",
    how_to_read=[
        "Compare branch share vs deposit share for productivity signals.",
        "Use state-level share efficiency to find above/below-weight markets.",
    ],
    limits=[
        "Bank matching uses name contains logic and may aggregate near-name variants.",
    ],
)

target_branches = branches[branches["institution_name"].str.contains(target_bank, case=False, na=False)].copy()
target_sod = sod[sod["institution_name"].str.contains(target_bank, case=False, na=False)].copy()

if target_branches.empty:
    st.warning(f"No branches matched '{target_bank}' in national data.")
    st.stop()

target_branch_count = len(target_branches)
target_deposits = target_sod["deposits"].sum() if not target_sod.empty else 0.0
target_states = target_branches["state_abbr"].nunique() if "state_abbr" in target_branches.columns else 0
target_counties = target_branches["county"].nunique() if "county" in target_branches.columns else 0

branch_share_pct = (target_branch_count / total_branches * 100) if total_branches > 0 else np.nan
deposit_share_pct = (target_deposits / total_deposits * 100) if total_deposits > 0 else np.nan

tb1, tb2, tb3, tb4 = st.columns(4)
tb1.metric("Target Branches", f"{target_branch_count:,}")
tb2.metric("Target States", f"{target_states:,}")
tb3.metric("Target Counties", f"{target_counties:,}")
tb4.metric("Target Deposits", f"${target_deposits/1e9:.1f}B")

tb5, tb6 = st.columns(2)
tb5.metric("Branch Share (National)", f"{branch_share_pct:.2f}%")
tb6.metric("Deposit Share (National)", f"{deposit_share_pct:.2f}%")

state_market = sod.groupby("state_abbr").agg(
    market_branches=("office_number", "count"),
    market_deposits=("deposits", "sum"),
).reset_index()
target_state = target_sod.groupby("state_abbr").agg(
    target_branches=("office_number", "count"),
    target_deposits=("deposits", "sum"),
).reset_index()
target_state = state_market.merge(target_state, on="state_abbr", how="left").fillna(0)
target_state["target_branches"] = target_state["target_branches"].astype(int)
target_state["branch_share_pct"] = np.where(
    target_state["market_branches"] > 0,
    target_state["target_branches"] / target_state["market_branches"] * 100,
    0,
)
target_state["deposit_share_pct"] = np.where(
    target_state["market_deposits"] > 0,
    target_state["target_deposits"] / target_state["market_deposits"] * 100,
    0,
)
target_state["share_efficiency"] = np.where(
    target_state["branch_share_pct"] > 0,
    target_state["deposit_share_pct"] / target_state["branch_share_pct"],
    np.nan,
)

fig_scatter = px.scatter(
    target_state[target_state["target_branches"] > 0],
    x="branch_share_pct",
    y="deposit_share_pct",
    size="market_deposits",
    hover_name="state_abbr",
    title=f"{target_bank}: Branch Share vs Deposit Share by State",
    labels={"branch_share_pct": "Branch Share (%)", "deposit_share_pct": "Deposit Share (%)"},
)
fig_scatter.add_shape(
    type="line",
    x0=0,
    y0=0,
    x1=max(1.0, float(target_state["branch_share_pct"].max())),
    y1=max(1.0, float(target_state["branch_share_pct"].max())),
    line=dict(dash="dash", color="gray"),
)
st.plotly_chart(fig_scatter, use_container_width=True)

state_display = target_state[target_state["target_branches"] > 0].sort_values(
    "target_deposits", ascending=False
).copy()
state_display["target_deposits"] = state_display["target_deposits"].apply(lambda x: f"${x/1e9:.1f}B")
state_display["market_deposits"] = state_display["market_deposits"].apply(lambda x: f"${x/1e9:.1f}B")
state_display["branch_share_pct"] = state_display["branch_share_pct"].apply(lambda x: f"{x:.2f}%")
state_display["deposit_share_pct"] = state_display["deposit_share_pct"].apply(lambda x: f"{x:.2f}%")
state_display["share_efficiency"] = state_display["share_efficiency"].apply(
    lambda x: f"{x:.2f}x" if pd.notna(x) else "N/A"
)
st.dataframe(
    state_display[[
        "state_abbr", "target_branches", "target_deposits",
        "branch_share_pct", "deposit_share_pct", "share_efficiency", "market_deposits",
    ]],
    hide_index=True,
    use_container_width=True,
)
export_button(target_state, "selected_bank_national_state_profile.csv", "Export Bank State Profile")

# --- Distance diagnostics (state vs national for selected bank) ---
st.markdown("---")
st.subheader("Selected Bank Proximity Benchmark (State vs National)")
render_analysis_help(
    "Proximity Benchmark",
    "Uses the same distance methodology as brownfield/performance, now benchmarked at national scope.",
    how_to_read=[
        "Selected state is the market; national footprint is the comparison baseline.",
        "Derived insights indicate whether spacing and competitive pressure are tighter or looser in that state.",
    ],
    limits=[
        "Distances are straight-line (haversine), not drive-time.",
    ],
)

distance_market_options = get_market_options(branches, target_bank, market_col="state_abbr")
distance_note = []
if not distance_market_options:
    st.info("No state-level benchmark options available for this selected bank.")
else:
    distance_state = st.selectbox("Benchmark State", distance_market_options, key="nat_distance_state")
    bench = build_branch_distance_benchmark(
        branches,
        target_bank,
        selected_market=distance_state,
        market_col="state_abbr",
    )

    d1, d2, d3 = st.columns(3)
    d1.metric("Target nearest-own (state)", format_miles(bench["own_market_mean"]))
    d2.metric("Target nearest-own (national)", format_miles(bench["own_all_mean"]))
    d3.metric("Target->competitor (state)", format_miles(bench["tgt_comp_market_mean"]))

    d4, d5, d6 = st.columns(3)
    d4.metric("Competitor nearest-own (state)", format_miles(bench["comp_market_mean"]))
    d5.metric("Competitor nearest-own (national)", format_miles(bench["comp_all_mean"]))
    d6.metric("Target->competitor (national)", format_miles(bench["tgt_comp_all_mean"]))

    spacing_df = pd.DataFrame({
        "distance_miles": np.concatenate([
            bench["own_nearest_market"].values if not bench["own_nearest_market"].empty else np.array([]),
            bench["own_nearest_all"].values if not bench["own_nearest_all"].empty else np.array([]),
            bench["comp_nearest_market"].values if not bench["comp_nearest_market"].empty else np.array([]),
            bench["comp_nearest_all"].values if not bench["comp_nearest_all"].empty else np.array([]),
        ]),
        "series": (
            ["Target: state nearest-own"] * len(bench["own_nearest_market"])
            + ["Target: national nearest-own"] * len(bench["own_nearest_all"])
            + ["Competitors: state nearest-own"] * len(bench["comp_nearest_market"])
            + ["Competitors: national nearest-own"] * len(bench["comp_nearest_all"])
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
            title="Nearest-Neighbor Distance Distribution (State vs National)",
            labels={"distance_miles": "Distance (miles)", "series": "Series"},
        )
        st.plotly_chart(fig_spacing, use_container_width=True)

    matrix_source = bench["target_market"] if len(bench["target_market"]) >= 2 else bench["target_geo"]
    matrix_scope = distance_state if len(bench["target_market"]) >= 2 else "national"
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

    distance_note = distance_insights(
        bench["own_market_mean"],
        bench["own_all_mean"],
        bench["comp_market_mean"],
        bench["comp_all_mean"],
        bench["tgt_comp_market_mean"],
        bench["tgt_comp_all_mean"],
    )

# --- Main insights ---
st.markdown("---")
st.subheader("Main Insights")
render_analysis_help(
    "Insight Summary",
    "Highlights key national signals and selected-bank strategic implications.",
    how_to_read=[
        "National insights describe structure and concentration.",
        "Selected bank insights indicate over/under-indexing and priority markets.",
    ],
)

national_insights: list[str] = []
selected_bank_insights: list[str] = []

top_bank = branches["institution_name"].value_counts().head(1)
if not top_bank.empty:
    top_name = top_bank.index[0]
    top_branches = int(top_bank.iloc[0])
    top_share = (top_branches / total_branches * 100) if total_branches > 0 else np.nan
    national_insights.append(
        f"Largest branch footprint is **{top_name}** with **{top_branches:,}** branches ({top_share:.1f}% of U.S. branches in this dataset)."
    )

if not state_hhi.empty:
    high_conc = int((state_hhi["concentration_band"] == "High").sum())
    low_conc = int((state_hhi["concentration_band"] == "Low").sum())
    national_insights.append(
        f"State concentration is uneven: **{high_conc}** high-concentration states vs **{low_conc}** low-concentration states."
    )
    most_conc = state_hhi.sort_values("hhi", ascending=False).head(1)
    if not most_conc.empty:
        national_insights.append(
            f"Most concentrated state in current data: **{most_conc.iloc[0]['state_abbr']}** (HHI {most_conc.iloc[0]['hhi']:.0f})."
        )

selected_bank_insights.append(
    f"**{target_bank}** holds **{branch_share_pct:.2f}%** branch share vs **{deposit_share_pct:.2f}%** deposit share nationally."
)
if pd.notna(branch_share_pct) and pd.notna(deposit_share_pct):
    if deposit_share_pct > branch_share_pct * 1.1:
        selected_bank_insights.append("Deposit share is above branch share, indicating above-weight deposit productivity.")
    elif deposit_share_pct < branch_share_pct * 0.9:
        selected_bank_insights.append("Deposit share is below branch share, indicating under-indexed deposits per location.")
    else:
        selected_bank_insights.append("Deposit share is roughly in line with branch share.")

active_states = target_state[target_state["target_branches"] >= 5].copy()
if not active_states.empty:
    best_state = active_states.sort_values("share_efficiency", ascending=False).head(1).iloc[0]
    weak_state = active_states.sort_values("share_efficiency", ascending=True).head(1).iloc[0]
    selected_bank_insights.append(
        f"Best share efficiency state: **{best_state['state_abbr']}** ({best_state['share_efficiency']:.2f}x deposit-share/branch-share)."
    )
    selected_bank_insights.append(
        f"Weakest share efficiency state: **{weak_state['state_abbr']}** ({weak_state['share_efficiency']:.2f}x)."
    )

if distance_note:
    selected_bank_insights.extend(distance_note)

ic1, ic2 = st.columns(2)
with ic1:
    st.markdown("**National Market Insights**")
    for line in national_insights:
        st.markdown(f"- {line}")
with ic2:
    st.markdown(f"**{target_bank} Insights**")
    for line in selected_bank_insights:
        st.markdown(f"- {line}")
