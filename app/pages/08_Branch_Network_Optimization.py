"""Page: Branch Network Optimization (MSA-level branch vs deposit share strategy)."""

import sys
import re
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
_APP = Path(__file__).resolve().parents[1]
for p in [str(_SRC), str(_APP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shared_components import (
    setup_page,
    require_data,
    get_data,
    get_cfg,
    render_analysis_help,
    export_button,
)
from branch_hub.analysis.network_optimization import (
    build_msa_share_panels,
    fit_s_curve_logit,
    predict_deposit_share_from_curve,
    compute_gap_analysis,
    compute_competitive_landscape,
    compute_geographic_coverage,
    fit_share_regression,
    invert_regression_for_branch_share,
    invert_curve_for_branch_share,
    format_top5_comparison,
)
from branch_hub.collectors.fdic import apply_sod_filters
from branch_hub.collectors.tract_demographics import TractDemographicsCollector


setup_page("Branch Network Optimization")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">Branch Network Optimization</p>', unsafe_allow_html=True)
st.caption(f"State context: **{cfg.get('state', 'N/A')}** | Target bank context: **{cfg.get('target_bank', 'N/A')}**")

branches = data.get("branches", pd.DataFrame())
sod = data.get("sod_filtered", data.get("sod", pd.DataFrame()))
multi_year_sod = data.get("multi_year_sod", pd.DataFrame())
demographics = data.get("demographics", pd.DataFrame())

# Enforce a consistent SOD filter baseline at page level (guards stale session payloads).
if not sod.empty:
    sod = apply_sod_filters(sod)
if not multi_year_sod.empty:
    multi_year_sod = apply_sod_filters(multi_year_sod)

if branches.empty or sod.empty:
    st.warning("Branch and SOD data are required. Load data from the sidebar first.")
    st.stop()


def _fmt_money_compact(value: float) -> str:
    v = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(v):
        return "N/A"
    av = abs(float(v))
    if av >= 1_000_000_000:
        return f"${v/1_000_000_000:,.2f}B"
    if av >= 1_000_000:
        return f"${v/1_000_000:,.1f}M"
    return f"${v:,.0f}"


def _norm_inst(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def _canonicalize_scope_institutions(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse institution name variants into one row per MSA-year bank."""
    if df.empty:
        return df

    required = {"state_abbr", "msa_name", "year", "institution_name", "branch_count", "deposits", "total_branches", "total_deposits"}
    if not required.issubset(set(df.columns)):
        return df

    work = df.copy()
    work["_inst_norm"] = work["institution_name"].astype(str).map(_norm_inst)

    name_map = (
        work.groupby(["_inst_norm", "institution_name"], dropna=False)["deposits"]
        .sum()
        .reset_index()
        .sort_values(["_inst_norm", "deposits"], ascending=[True, False])
        .drop_duplicates("_inst_norm")
        .set_index("_inst_norm")["institution_name"]
        .to_dict()
    )

    agg_map: dict[str, str] = {
        "branch_count": "sum",
        "deposits": "sum",
        "total_branches": "max",
        "total_deposits": "max",
    }
    for col in [
        "num_competitors",
        "hhi",
        "msa_population",
        "msa_median_income",
        "msa_pop_growth_1y",
        "msa_income_growth_1y",
        "county_count",
    ]:
        if col in work.columns:
            agg_map[col] = "max"

    out = (
        work.groupby(["state_abbr", "msa_name", "year", "_inst_norm"], dropna=False)
        .agg(agg_map)
        .reset_index()
    )
    out["institution_name"] = out["_inst_norm"].map(name_map).fillna(out["_inst_norm"])
    out["branch_share_pct"] = np.where(
        out["total_branches"] > 0,
        out["branch_count"] / out["total_branches"] * 100.0,
        0.0,
    )
    out["deposit_share_pct"] = np.where(
        out["total_deposits"] > 0,
        out["deposits"] / out["total_deposits"] * 100.0,
        0.0,
    )
    out["deposit_rank"] = out.groupby(["state_abbr", "msa_name", "year"])["deposit_share_pct"].rank(
        method="min", ascending=False
    )
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def _load_county_panel(state_name: str) -> pd.DataFrame:
    return TractDemographicsCollector().get_state_county_panel(state_name)


@st.cache_data(ttl=3600, show_spinner=False)
def _load_tract_snapshot(state_name: str, year: int) -> pd.DataFrame:
    return TractDemographicsCollector().get_state_tract_year(state_name, int(year))


@st.cache_data(ttl=3600, show_spinner="Preparing MSA network optimization dataset...")
def _prepare_panels(
    branches_df: pd.DataFrame,
    sod_df: pd.DataFrame,
    multi_year_sod_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    county_panel_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    return build_msa_share_panels(
        branches_df=branches_df,
        sod_df=sod_df,
        multi_year_sod_df=multi_year_sod_df,
        demographics_df=demographics_df,
        county_panel_df=county_panel_df,
    )


def _compute_gap_cached(
    panel_df: pd.DataFrame,
    target_bank: str,
    target_mode: str,
    manual_target_share: float | None,
    margin_pct: float,
    horizon_years: int,
    model_version: str = "v1",
) -> pd.DataFrame:
    return compute_gap_analysis(
        panel_df=panel_df,
        target_bank=target_bank,
        target_mode=target_mode,
        manual_target_share=manual_target_share,
        margin_pct=margin_pct,
        horizon_years=horizon_years,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def _compute_landscape_cached(panel_df: pd.DataFrame) -> pd.DataFrame:
    return compute_competitive_landscape(panel_df)


county_panel = _load_county_panel(cfg.get("state", ""))
panels = _prepare_panels(branches, sod, multi_year_sod, demographics, county_panel)
panel = panels.get("panel", pd.DataFrame())
county_market = panels.get("county_market", pd.DataFrame())

if panel.empty:
    st.warning("Could not build MSA panel from the loaded data. Try a different state or re-load data.")
    st.stop()

# ---------------------------------------------------------------------------
# Filters bar
# ---------------------------------------------------------------------------
st.markdown("---")
render_analysis_help(
    "Branch Network Optimization Filters",
    "Configure geography, institution, time window, and target share objective for optimization.",
    how_to_read=[
        "State + MSA scope controls which markets are in all sections below.",
        "Time range controls both S-curve fitting and 5-year projection baselines.",
        "Target share can be automatic (beat rank-6) or manually overridden.",
    ],
    limits=[
        "When only one year is loaded, projection and churn metrics become static approximations.",
    ],
)

state_options = sorted(panel["state_abbr"].dropna().astype(str).unique().tolist())
if not state_options:
    st.warning("No state values found in MSA panel.")
    st.stop()

if "state_abbr" in branches.columns and branches["state_abbr"].notna().any():
    default_state = str(branches["state_abbr"].dropna().iloc[0])
else:
    default_state = state_options[0]

default_states = [default_state] if default_state in state_options else [state_options[0]]

f1, f2, f3, f4, f5 = st.columns([1.1, 1.8, 1.7, 1.3, 1.5])
with f1:
    selected_states = st.multiselect(
        "State",
        options=state_options,
        default=default_states,
        key="bno_state_scope",
    )

state_scoped = panel[panel["state_abbr"].isin(selected_states)] if selected_states else panel.copy()
msa_options = sorted(state_scoped["msa_name"].dropna().astype(str).unique().tolist())

with f2:
    selected_msas = st.multiselect(
        "MSA (multi-select)",
        options=msa_options,
        default=[],
        key="bno_msa_scope",
        help="Leave empty to analyze all MSAs in the selected state scope.",
    )

pre_scope = state_scoped.copy()
if selected_msas:
    pre_scope = pre_scope[pre_scope["msa_name"].isin(selected_msas)]
pre_scope = _canonicalize_scope_institutions(pre_scope)

inst_options = sorted(pre_scope["institution_name"].dropna().astype(str).unique().tolist())
if not inst_options:
    st.warning("No institutions available after state/MSA filter.")
    st.stop()

cfg_target = str(cfg.get("target_bank", "")).strip().lower()
cfg_target_norm = _norm_inst(cfg_target)
default_inst = next(
    (
        b for b in inst_options
        if cfg_target_norm and _norm_inst(b) == cfg_target_norm
    ),
    next(
        (
            b for b in inst_options
            if cfg_target_norm and cfg_target_norm in _norm_inst(b)
        ),
        inst_options[0],
    ),
)

with f3:
    target_bank = st.selectbox(
        "Institution",
        options=inst_options,
        index=inst_options.index(default_inst),
        key="bno_target_bank",
    )

years_all = sorted(pre_scope["year"].dropna().astype(int).unique().tolist())
if not years_all:
    st.warning("No year values available in panel.")
    st.stop()

with f4:
    if len(years_all) > 1:
        time_range = st.select_slider(
            "Time range",
            options=years_all,
            value=(years_all[0], years_all[-1]),
            key="bno_year_range",
        )
    else:
        st.text_input("Time range", value=str(years_all[0]), disabled=True)
        time_range = (years_all[0], years_all[0])

with f5:
    target_mode_label = st.radio(
        "Target deposit share",
        ["Beat #5 + margin (strict top-5)", "Beat #6 + margin (entry threshold)", "Manual target"],
        horizontal=False,
        index=0,
        key="bno_target_mode",
    )

if target_mode_label == "Beat #5 + margin (strict top-5)":
    margin_rank_label = "#5"
elif target_mode_label == "Beat #6 + margin (entry threshold)":
    margin_rank_label = "#6"
else:
    margin_rank_label = "#5"

margin_col, manual_col = st.columns(2)
with margin_col:
    margin_pct = st.number_input(
        f"Margin above rank {margin_rank_label} (pp)",
        min_value=0.0,
        max_value=10.0,
        value=0.25,
        step=0.05,
        key="bno_margin_pp",
    )

with manual_col:
    manual_target_share = st.number_input(
        "Manual target deposit share (%)",
        min_value=0.1,
        max_value=95.0,
        value=5.0,
        step=0.1,
        key="bno_manual_target",
        disabled=target_mode_label != "Manual target",
    )

scope = pre_scope[(pre_scope["year"] >= int(time_range[0])) & (pre_scope["year"] <= int(time_range[1]))].copy()
if scope.empty:
    st.warning("No rows remain after selected time range.")
    st.stop()

county_scope = county_market[(county_market["state_abbr"].isin(selected_states)) & (county_market["year"] >= int(time_range[0])) & (county_market["year"] <= int(time_range[1]))].copy()
if selected_msas:
    county_scope = county_scope[county_scope["msa_name"].isin(selected_msas)]

analysis_msas = sorted(scope["msa_name"].dropna().astype(str).unique().tolist())
latest_year = int(scope["year"].max())

k1, k2, k3, k4 = st.columns(4)
k1.metric("MSAs in scope", len(analysis_msas))
k2.metric("Institutions in scope", scope["institution_name"].nunique())
k3.metric("Years in scope", scope["year"].nunique())
k4.metric("Latest year", latest_year)

focus_msa = st.selectbox(
    "Focus MSA (historical view + scenario drill-down)",
    options=analysis_msas,
    key="bno_focus_msa",
)
focus_scope = scope[scope["msa_name"] == focus_msa].copy()
if focus_scope.empty:
    st.warning("No rows found for focus MSA in current scope.")
    st.stop()

st.markdown("---")
st.subheader("Historical View: Selected Bank in Focus MSA")
render_analysis_help(
    "Historical View",
    "Shows how the selected bank's branch share, deposit share, and rank changed over time in the focus MSA, plus the moving top-5/top-6 threshold.",
    how_to_read=[
        "Compare target bank deposit share trend versus rank-5/rank-6 threshold trend.",
        "If target share rises but threshold rises faster, the top-5 gap is widening.",
        "Use this before reading branch deficit recommendations.",
    ],
    limits=[
        "If only one year is loaded, trend interpretation is limited to a point-in-time snapshot.",
    ],
)

target_hist = focus_scope[
    focus_scope["institution_name"].astype(str).map(_norm_inst) == _norm_inst(target_bank)
].copy()
target_hist = target_hist.sort_values("year")

bench_rows = []
for year, g in focus_scope.groupby("year"):
    gs = g.sort_values("deposit_share_pct", ascending=False).reset_index(drop=True)
    top5_cut = float(gs.iloc[4]["deposit_share_pct"]) if len(gs) >= 5 else float(gs["deposit_share_pct"].max())
    top6_cut = float(gs.iloc[5]["deposit_share_pct"]) if len(gs) >= 6 else top5_cut
    bench_rows.append(
        {
            "year": int(year),
            "top5_cutoff_pct": top5_cut,
            "top6_cutoff_pct": top6_cut,
            "num_banks": int(gs["institution_name"].nunique()),
        }
    )
bench_df = pd.DataFrame(bench_rows).sort_values("year")

if target_hist.empty:
    st.info(f"{target_bank} has no footprint in {focus_msa} for the selected scope.")
else:
    hist = target_hist.merge(bench_df, on="year", how="left")
    start = hist.iloc[0]
    end = hist.iloc[-1]
    dep_change = float(end["deposit_share_pct"] - start["deposit_share_pct"])
    br_change = float(end["branch_share_pct"] - start["branch_share_pct"])
    rank_change = float(start["deposit_rank"] - end["deposit_rank"])
    gap6_start = float(start["top6_cutoff_pct"] - start["deposit_share_pct"])
    gap6_end = float(end["top6_cutoff_pct"] - end["deposit_share_pct"])

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Current deposit rank", f"{int(round(end['deposit_rank']))}")
    h2.metric("Deposit share change", f"{dep_change:+.2f} pp")
    h3.metric("Branch share change", f"{br_change:+.2f} pp")
    h4.metric("Gap to rank-6 cutoff", f"{gap6_end:+.2f} pp", delta=f"{(gap6_end-gap6_start):+.2f} pp vs start")

    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Scatter(
            x=hist["year"],
            y=hist["deposit_share_pct"],
            mode="lines+markers",
            name=f"{target_bank} deposit share",
            line=dict(color="#0f6c8d", width=3),
        )
    )
    fig_hist.add_trace(
        go.Scatter(
            x=hist["year"],
            y=hist["branch_share_pct"],
            mode="lines+markers",
            name=f"{target_bank} branch share",
            line=dict(color="#2563eb", width=2, dash="dot"),
        )
    )
    fig_hist.add_trace(
        go.Scatter(
            x=hist["year"],
            y=hist["top5_cutoff_pct"],
            mode="lines",
            name="Top-5 cutoff (deposit share)",
            line=dict(color="#ef4444", width=2),
        )
    )
    fig_hist.add_trace(
        go.Scatter(
            x=hist["year"],
            y=hist["top6_cutoff_pct"],
            mode="lines",
            name="Top-6 cutoff (deposit share)",
            line=dict(color="#f97316", width=2, dash="dash"),
        )
    )
    fig_hist.update_layout(
        title=f"{focus_msa}: historical share context",
        xaxis_title="Year",
        yaxis_title="Share (%)",
        height=440,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    fig_rank = go.Figure()
    fig_rank.add_trace(
        go.Scatter(
            x=hist["year"],
            y=hist["deposit_rank"],
            mode="lines+markers+text",
            text=hist["deposit_rank"].round(0).astype(int),
            textposition="top center",
            name="Deposit rank",
            line=dict(color="#334155", width=2),
        )
    )
    fig_rank.update_yaxes(autorange="reversed", title="Rank (1 = best)")
    fig_rank.update_layout(title=f"{focus_msa}: {target_bank} rank trend", xaxis_title="Year", height=320)
    st.plotly_chart(fig_rank, use_container_width=True)

    if scope["year"].nunique() <= 1:
        st.info("Historical trend requires multi-year SOD. Enable **Load historical SOD** in sidebar and reload.")
    else:
        if gap6_end < gap6_start:
            st.success("Top-5 entry gap is narrowing over time in this MSA.")
        elif gap6_end > gap6_start:
            st.warning("Top-5 entry gap is widening over time in this MSA.")
        else:
            st.info("Top-5 entry gap is stable over time in this MSA.")

# ---------------------------------------------------------------------------
# Section A - S-Curve Scatter
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Section A - Branch Share vs Deposit Share (S-Curve)")
render_analysis_help(
    "S-Curve Scatter",
    "Cross-sectional branch share vs deposit share within each MSA-year, plus fitted S-curve to reflect diminishing returns at high branch density.",
    how_to_read=[
        "Points above the parity line indicate deposit share above branch share (higher productivity).",
        "S-curve midpoint indicates where additional branches begin to convert faster into deposits.",
        "Use year scrub and trajectory chart to inspect how banks move over time.",
    ],
    limits=[
        "S-curve fit is empirical on historical shares and does not encode explicit causal levers.",
    ],
)

chart_msa = focus_msa
sa1, sa2 = st.columns([1.2, 2.0])
with sa1:
    st.text_input("MSA for detailed S-curve", value=chart_msa, disabled=True, key="bno_chart_msa_locked")

msa_years = sorted(scope[scope["msa_name"] == chart_msa]["year"].dropna().astype(int).unique().tolist())
with sa2:
    if not msa_years:
        st.warning("No years available for selected MSA.")
        st.stop()
    if len(msa_years) == 1:
        st.text_input("Time scrub", value=str(msa_years[0]), disabled=True, key="bno_year_scrub_single")
        year_scrub = int(msa_years[0])
    else:
        year_scrub = st.slider(
            "Time scrub",
            min_value=min(msa_years),
            max_value=max(msa_years),
            value=max(msa_years),
            step=1,
            key="bno_year_scrub",
        )

chart_cross = scope[(scope["msa_name"] == chart_msa) & (scope["year"] == year_scrub)].copy()
chart_cross = chart_cross.sort_values("deposit_share_pct", ascending=False)

label_defaults = chart_cross.head(8)["institution_name"].astype(str).tolist()
if target_bank in chart_cross["institution_name"].values and target_bank not in label_defaults:
    label_defaults = [target_bank] + label_defaults[:-1]

label_banks = st.multiselect(
    "Banks to label / trajectory",
    options=chart_cross["institution_name"].astype(str).tolist(),
    default=[b for b in label_defaults if b in chart_cross["institution_name"].astype(str).tolist()],
    key="bno_label_banks",
)

curve_fit = fit_s_curve_logit(scope[scope["msa_name"] == chart_msa][["branch_share_pct", "deposit_share_pct"]])

fig_scatter = go.Figure()
fig_scatter.add_trace(
    go.Scatter(
        x=chart_cross["branch_share_pct"],
        y=chart_cross["deposit_share_pct"],
        mode="markers",
        marker=dict(size=9, color="#94a3b8", opacity=0.6),
        name="All banks",
        customdata=np.stack([
            chart_cross["institution_name"],
            chart_cross["branch_count"],
            chart_cross["deposits"] / 1e6,
            chart_cross["deposit_rank"],
        ], axis=-1),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Branch share: %{x:.2f}%<br>"
            "Deposit share: %{y:.2f}%<br>"
            "Branches: %{customdata[1]:.0f}<br>"
            "Deposits: $%{customdata[2]:,.1f}M<br>"
            "Rank: %{customdata[3]:.0f}<extra></extra>"
        ),
    )
)

label_df = chart_cross[chart_cross["institution_name"].isin(label_banks)].copy()
if not label_df.empty:
    fig_scatter.add_trace(
        go.Scatter(
            x=label_df["branch_share_pct"],
            y=label_df["deposit_share_pct"],
            mode="markers+text",
            marker=dict(size=11, color="#0f6c8d", line=dict(width=1, color="#083a51")),
            text=label_df["institution_name"],
            textposition="top center",
            name="Selected banks",
            hoverinfo="skip",
        )
    )

if curve_fit.get("ok"):
    x_max = max(5.0, float(scope[scope["msa_name"] == chart_msa]["branch_share_pct"].max()) * 1.2)
    x_grid = np.linspace(0.0, min(100.0, x_max), 180)
    y_grid = [predict_deposit_share_from_curve(float(x), curve_fit) for x in x_grid]
    fig_scatter.add_trace(
        go.Scatter(
            x=x_grid,
            y=y_grid,
            mode="lines",
            line=dict(color="#ef4444", width=3),
            name=f"S-curve fit (R²={curve_fit.get('r2', np.nan):.2f})",
        )
    )

axis_cap = max(10.0, float(chart_cross[["branch_share_pct", "deposit_share_pct"]].max().max()) * 1.2)
fig_scatter.add_trace(
    go.Scatter(
        x=[0, axis_cap],
        y=[0, axis_cap],
        mode="lines",
        line=dict(color="#64748b", dash="dash"),
        name="Parity line",
    )
)
fig_scatter.update_layout(
    title=f"{chart_msa} | {year_scrub} cross-section",
    xaxis_title="Branch share (%)",
    yaxis_title="Deposit share (%)",
    legend_title_text="Series",
    height=620,
)
st.plotly_chart(fig_scatter, use_container_width=True)

sm1, sm2, sm3, sm4 = st.columns(4)
sm1.metric("Banks in cross-section", f"{len(chart_cross):,}")
sm2.metric("Curve observations", f"{int(curve_fit.get('n_obs', 0)):,}" if curve_fit.get("ok") else "N/A")
sm3.metric("Curve R²", f"{curve_fit.get('r2', np.nan):.3f}" if curve_fit.get("ok") else "N/A")

cur_target = chart_cross[
    chart_cross["institution_name"].astype(str).map(_norm_inst) == _norm_inst(target_bank)
]
if not cur_target.empty:
    sm4.metric(
        f"{target_bank} share",
        f"{float(cur_target.iloc[0]['deposit_share_pct']):.2f}% dep / {float(cur_target.iloc[0]['branch_share_pct']):.2f}% br",
    )
else:
    sm4.metric(f"{target_bank} share", "No footprint")

traj = scope[(scope["msa_name"] == chart_msa) & (scope["institution_name"].isin(label_banks))].copy()
if not traj.empty and traj["year"].nunique() > 1:
    traj = traj.sort_values(["institution_name", "year"])
    fig_traj = px.line(
        traj,
        x="branch_share_pct",
        y="deposit_share_pct",
        color="institution_name",
        markers=True,
        text="year",
        title=f"Trajectory in share space ({chart_msa})",
        labels={"branch_share_pct": "Branch share (%)", "deposit_share_pct": "Deposit share (%)"},
    )
    fig_traj.update_traces(textposition="top center")
    st.plotly_chart(fig_traj, use_container_width=True)

# ---------------------------------------------------------------------------
# Section B - Gap analysis
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Section B - Gap Analysis: How many branches are we short today?")
render_analysis_help(
    "Gap Analysis",
    "For each MSA, computes target-bank branch deficit needed to reach a target deposit share using the fitted S-curve.",
    how_to_read=[
        "Target share can be strict top-5 (beat rank #5) or entry-threshold (beat rank #6), plus margin.",
        "Branch deficit > 0 implies required openings; < 0 implies branch surplus vs target.",
        "Top-5 now vs projected helps benchmark against evolving competitive cohort.",
        "Years-to-target uses the target bank's observed deposit-share trend in this MSA.",
    ],
    limits=[
        "Branch deficit is an as-of-latest-year equivalent count; it does not specify exact site locations.",
        "5-year projection is trend extrapolation from observed share trajectories, not a structural macro forecast.",
    ],
)

if target_mode_label == "Beat #5 + margin (strict top-5)":
    mode_key = "beat_5th"
elif target_mode_label == "Beat #6 + margin (entry threshold)":
    mode_key = "beat_6th"
else:
    mode_key = "manual"

if mode_key == "beat_5th":
    st.caption("Target basis: beat current rank #5 deposit share plus configured margin.")
elif mode_key == "beat_6th":
    st.caption("Target basis: beat current rank #6 deposit share plus configured margin (entry-threshold proxy).")
else:
    st.caption("Target basis: manual target deposit share.")

gap_df = _compute_gap_cached(
    panel_df=scope,
    target_bank=target_bank,
    target_mode=mode_key,
    manual_target_share=float(manual_target_share) if mode_key == "manual" else None,
    margin_pct=float(margin_pct),
    horizon_years=5,
    model_version="v4",
)

if gap_df.empty:
    st.info("Not enough data to compute MSA gap analysis in the current scope.")
else:
    gap_df = gap_df.copy()
    if "target_basis_rank" not in gap_df.columns:
        if mode_key == "manual":
            gap_df["target_basis_rank"] = "manual"
        elif mode_key == "beat_5th":
            gap_df["target_basis_rank"] = "5"
        else:
            gap_df["target_basis_rank"] = "6"
    if "target_deposit_share_slope_pp_per_year" not in gap_df.columns:
        gap_df["target_deposit_share_slope_pp_per_year"] = np.nan
    if "years_to_target_at_trend" not in gap_df.columns:
        gap_df["years_to_target_at_trend"] = np.nan
    if "required_branch_method" not in gap_df.columns:
        gap_df["required_branch_method"] = "proportional_fallback"

    # Hard consistency guard:
    # Recompute proportional requirements when method says fallback OR row math is inconsistent.
    cbr_all = pd.to_numeric(gap_df.get("current_branch_share_pct", np.nan), errors="coerce")
    cdep_all = pd.to_numeric(gap_df.get("current_deposit_share_pct", np.nan), errors="coerce")
    tdep_all = pd.to_numeric(gap_df.get("target_deposit_share_pct", np.nan), errors="coerce")
    cur_br_all = pd.to_numeric(gap_df.get("current_branch_count", np.nan), errors="coerce")
    req_share_all = pd.to_numeric(gap_df.get("required_branch_share_pct", np.nan), errors="coerce")
    req_br_all = pd.to_numeric(gap_df.get("required_branch_count", np.nan), errors="coerce")

    inferred_market_total_all = np.where(
        (cbr_all > 0) & cur_br_all.notna(),
        cur_br_all / (cbr_all / 100.0),
        np.nan,
    )
    expected_share_all = np.where(
        (cdep_all > 0) & (cbr_all > 0),
        cbr_all * (tdep_all / cdep_all),
        tdep_all,
    )
    expected_share_all = np.clip(expected_share_all, 0.0, 100.0)
    expected_req_br_all = np.where(
        np.isfinite(inferred_market_total_all) & (inferred_market_total_all > 0),
        np.ceil((expected_share_all / 100.0) * inferred_market_total_all),
        np.nan,
    )
    expected_def_all = np.where(
        np.isfinite(expected_req_br_all) & cur_br_all.notna(),
        expected_req_br_all - cur_br_all,
        np.nan,
    )

    method_fallback_mask = gap_df["required_branch_method"].astype(str).str.lower().str.contains("fallback", na=False)
    inconsistent_mask = (
        np.isfinite(expected_share_all)
        & (
            (np.abs(req_share_all - expected_share_all) > 0.25)
            | (np.abs(req_br_all - expected_req_br_all) > 1.0)
        )
    )
    recompute_mask = method_fallback_mask | inconsistent_mask

    if np.any(recompute_mask):
        gap_df.loc[recompute_mask, "required_branch_method"] = "proportional_fallback"
        gap_df.loc[recompute_mask, "required_branch_share_pct"] = expected_share_all[recompute_mask]
        gap_df.loc[recompute_mask, "required_branch_count"] = np.where(
            np.isfinite(expected_req_br_all[recompute_mask]),
            np.round(expected_req_br_all[recompute_mask]),
            np.nan,
        )
        gap_df.loc[recompute_mask, "branch_deficit"] = np.where(
            np.isfinite(expected_def_all[recompute_mask]),
            np.round(expected_def_all[recompute_mask]),
            np.nan,
        )
    gap_df["top5_now_vs_5y"] = gap_df.apply(
        lambda r: format_top5_comparison(r.get("top5_current", ""), r.get("top5_projected_5y", "")),
        axis=1,
    )

    g1, g2, g3, g4 = st.columns(4)
    g1.metric("MSAs evaluated", f"{len(gap_df):,}")
    g2.metric("Openings needed (sum +ve)", f"{int(gap_df['branch_deficit'].clip(lower=0).sum()):,}")
    g3.metric("Median deficit", f"{gap_df['branch_deficit'].median():.0f}")
    g4.metric("Largest deficit", f"{gap_df['branch_deficit'].max():.0f}")

    fig_gap = px.bar(
        gap_df.sort_values("branch_deficit", ascending=False).head(20),
        x="msa_name",
        y="branch_deficit",
        color="branch_deficit",
        color_continuous_scale="RdYlGn_r",
        title="Branch deficit by MSA (positive = openings needed)",
        labels={"msa_name": "MSA", "branch_deficit": "Branch deficit"},
    )
    fig_gap.update_xaxes(tickangle=-40)
    st.plotly_chart(fig_gap, use_container_width=True)

    display = gap_df[[
        "msa_name",
        "current_rank",
        "current_branch_share_pct",
        "current_deposit_share_pct",
        "target_deposit_share_pct",
        "target_basis_rank",
        "target_deposit_share_slope_pp_per_year",
        "years_to_target_at_trend",
        "required_branch_share_pct",
        "current_branch_count",
        "required_branch_count",
        "branch_deficit",
        "required_branch_method",
        "top5_now_vs_5y",
        "top5_avg_branch_count",
        "top5_avg_branch_growth_pct",
        "curve_r2",
    ]].copy()

    pct_cols = [
        "current_branch_share_pct",
        "current_deposit_share_pct",
        "target_deposit_share_pct",
        "required_branch_share_pct",
        "top5_avg_branch_growth_pct",
    ]
    for c in pct_cols:
        display[c] = pd.to_numeric(display[c], errors="coerce").map(lambda x: f"{x:.2f}%" if pd.notna(x) else "N/A")

    display["target_deposit_share_slope_pp_per_year"] = pd.to_numeric(
        display["target_deposit_share_slope_pp_per_year"], errors="coerce"
    ).map(lambda x: f"{x:+.2f} pp/yr" if pd.notna(x) else "N/A")

    def _fmt_years(val):
        x = pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0]
        if pd.isna(x):
            return "Unclear (flat/negative trend)"
        if float(x) <= 0.05:
            return "Already at target"
        return f"{float(x):.1f} years"

    display["years_to_target_at_trend"] = display["years_to_target_at_trend"].map(_fmt_years)

    display["top5_avg_branch_count"] = pd.to_numeric(display["top5_avg_branch_count"], errors="coerce").map(
        lambda x: f"{x:.1f}" if pd.notna(x) else "N/A"
    )
    display["curve_r2"] = pd.to_numeric(display["curve_r2"], errors="coerce").map(lambda x: f"{x:.2f}" if pd.notna(x) else "N/A")
    display["target_basis_rank"] = display["target_basis_rank"].map(
        lambda x: "Manual" if str(x) == "manual" else (f"Rank #{str(x)}" if pd.notna(x) else "N/A")
    )
    display["required_branch_method"] = display["required_branch_method"].map(
        lambda x: "S-curve inversion" if str(x) == "s_curve" else ("Proportional fallback" if str(x) == "proportional_fallback" else "N/A")
    )

    st.dataframe(display, hide_index=True, use_container_width=True)
    export_button(gap_df, "branch_network_gap_analysis.csv", "Export Gap Analysis")

    focus_gap = gap_df[gap_df["msa_name"] == focus_msa]
    if not focus_gap.empty:
        fr = focus_gap.iloc[0]
        deficit_raw = pd.to_numeric(pd.Series([fr.get("branch_deficit", np.nan)]), errors="coerce").iloc[0]
        deficit_known = pd.notna(deficit_raw)
        deficit = int(round(float(deficit_raw))) if deficit_known else 0
        years_est = pd.to_numeric(pd.Series([fr.get("years_to_target_at_trend", np.nan)]), errors="coerce").iloc[0]
        current_dep = pd.to_numeric(pd.Series([fr.get("current_deposit_share_pct", np.nan)]), errors="coerce").iloc[0]
        target_dep = pd.to_numeric(pd.Series([fr.get("target_deposit_share_pct", np.nan)]), errors="coerce").iloc[0]
        basis = str(fr.get("target_basis_rank", ""))
        if basis == "manual":
            basis_txt = "manual target"
        elif basis in {"5", "6"}:
            basis_txt = f"rank #{basis} + margin"
        elif mode_key == "beat_5th":
            basis_txt = "rank #5 + margin"
        elif mode_key == "beat_6th":
            basis_txt = "rank #6 + margin"
        else:
            basis_txt = "configured target"
        method = str(fr.get("required_branch_method", ""))
        method_txt = "S-curve inversion" if method == "s_curve" else "proportional fallback"
        curve_r2 = pd.to_numeric(pd.Series([fr.get("curve_r2", np.nan)]), errors="coerce").iloc[0]
        curve_txt = f"{curve_r2:.2f}" if pd.notna(curve_r2) else "N/A"
        if pd.notna(years_est):
            years_txt = "already at/above target" if float(years_est) <= 0.05 else f"~{float(years_est):.1f} years at current trend"
        else:
            years_txt = "timing unclear at current trend (flat/negative share trend)"
        if not deficit_known:
            delta_txt = "has insufficient data to estimate branch deficit"
        elif deficit > 0:
            delta_txt = f"needs ~{deficit} net additional branch(es)"
        elif deficit < 0:
            delta_txt = f"is already above modeled requirement by ~{abs(deficit)} branch(es)"
        else:
            delta_txt = "is at modeled branch requirement"
        current_dep_txt = f"{current_dep:.2f}%" if pd.notna(current_dep) else "N/A"
        target_dep_txt = f"{target_dep:.2f}%" if pd.notna(target_dep) else "N/A"
        st.info(
            f"For **{focus_msa}**, **{target_bank}** currently {delta_txt} to meet "
            f"the target deposit share (**{target_dep_txt}**, basis: **{basis_txt}**). "
            f"Current deposit share: **{current_dep_txt}**. "
            f"Branch requirement method: **{method_txt}** (S-curve R²: **{curve_txt}**). "
            f"This is an as-of-now equivalence; exact site placement is not solved in this section. "
            f"Expected timing: **{years_txt}**."
        )

# ---------------------------------------------------------------------------
# Section C - Competitive landscape, saturation, coverage, and regression
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Section C - Competitive Landscape, Saturation & Predictive Inversion")
render_analysis_help(
    "Competitive Landscape",
    "Combines concentration metrics, stability/churn proxies, geographic spread, and regression inversion to estimate required branch share for target outcomes.",
    how_to_read=[
        "Higher HHI and lower churn imply higher switching difficulty.",
        "Coverage compactness shows whether the MSA is concentrated in a few counties/tracts.",
        "Regression inversion gives an alternate required branch share estimate versus S-curve inversion.",
    ],
    limits=[
        "Population and income overlays depend on county/tract alignment quality and available years.",
    ],
)

landscape = _compute_landscape_cached(scope)
if landscape.empty:
    st.info("Not enough data to compute competitive landscape metrics in this scope.")
    st.stop()

context_latest = (
    scope[scope["year"] == latest_year]
    .groupby("msa_name", as_index=False)
    .agg(
        msa_population=("msa_population", "max"),
        msa_median_income=("msa_median_income", "max"),
        county_count=("county_count", "max"),
        total_branches=("total_branches", "max"),
    )
)
landscape = landscape.merge(context_latest, on="msa_name", how="left", suffixes=("", "_ctx"))
for col in ["msa_population", "msa_median_income", "county_count", "total_branches"]:
    ctx_col = f"{col}_ctx"
    if col not in landscape.columns and ctx_col in landscape.columns:
        landscape = landscape.rename(columns={ctx_col: col})
    elif ctx_col in landscape.columns:
        landscape[col] = pd.to_numeric(landscape[col], errors="coerce").fillna(
            pd.to_numeric(landscape[ctx_col], errors="coerce")
        )
        landscape = landscape.drop(columns=[ctx_col])

cl1, cl2 = st.columns([1.1, 2.2])
with cl1:
    detail_msa = focus_msa
    st.text_input("MSA detail view", value=detail_msa, disabled=True, key="bno_detail_msa_locked")
    coverage_target = st.slider("Coverage target (%)", min_value=40, max_value=95, value=80, step=5, key="bno_cov_target")

with cl2:
    display_cols = [
        "msa_name",
        "hhi",
        "num_competitors",
        "top5_churn_rate",
        "mean_abs_share_change_pct",
        "switching_difficulty_index",
        "branches_per_10k",
        "msa_population",
        "msa_median_income",
    ]
    for col in display_cols:
        if col not in landscape.columns:
            landscape[col] = np.nan
    landscape_display = landscape[display_cols].copy()
    landscape_display = landscape_display.sort_values("switching_difficulty_index", ascending=False)
    st.dataframe(landscape_display, hide_index=True, use_container_width=True)

export_button(landscape, "branch_network_competitive_landscape.csv", "Export Competitive Landscape")

# Detail cards
msa_row = landscape[landscape["msa_name"] == detail_msa]
if not msa_row.empty:
    r = msa_row.iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("HHI", f"{float(r['hhi']):.0f}")
    c2.metric("Competitors", f"{int(r['num_competitors'])}")
    c3.metric("Top-5 churn", f"{float(r['top5_churn_rate'])*100:.1f}%")
    c4.metric("Share stability", f"{float(r['mean_abs_share_change_pct']):.2f} pp")
    c5.metric("Switching difficulty", f"{float(r['switching_difficulty_index']):.1f}/100")

# Geographic spread
year_detail = int(scope[scope["msa_name"] == detail_msa]["year"].max())
tract_snapshot = _load_tract_snapshot(cfg.get("state", ""), year_detail)
coverage = compute_geographic_coverage(
    county_market_df=county_scope,
    msa_name=detail_msa,
    year=year_detail,
    coverage_target_pct=float(coverage_target),
    tract_df=tract_snapshot,
)

summary = coverage.get("summary", {})
if summary:
    gc1, gc2, gc3, gc4 = st.columns(4)
    gc1.metric("Counties needed", f"{summary.get('counties_needed', 0)}/{summary.get('counties_total', 0)}")
    gc2.metric("Branches in core counties", f"{summary.get('branches_in_needed_counties', 0):,}")
    gc3.metric("Dispersion", summary.get("dispersion_label", "N/A"))
    gc4.metric("Population covered target", f"{summary.get('coverage_target_pct', 0):.0f}%")

    county_cov = coverage.get("county_table", pd.DataFrame())
    if not county_cov.empty:
        county_cov = county_cov.copy()
        if "county_branches" in county_cov.columns:
            county_cov["county_branches"] = pd.to_numeric(county_cov["county_branches"], errors="coerce").map(
                lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A"
            )
        if "county_deposits" in county_cov.columns:
            county_cov["county_deposits"] = county_cov["county_deposits"].map(_fmt_money_compact)
        county_cov["population"] = county_cov["population"].map(lambda x: f"{x:,.0f}")
        county_cov["population_share_pct"] = county_cov["population_share_pct"].map(lambda x: f"{x:.2f}%")
        county_cov["cum_population_share_pct"] = county_cov["cum_population_share_pct"].map(lambda x: f"{x:.2f}%")
        st.markdown("**County coverage ranking**")
        st.dataframe(county_cov.head(20), hide_index=True, use_container_width=True)

    tract_cov = coverage.get("tract_table", pd.DataFrame())
    if not tract_cov.empty:
        tract_show = tract_cov.copy()
        tract_show["population"] = tract_show["population"].map(lambda x: f"{x:,.0f}")
        tract_show["population_share_pct"] = tract_show["population_share_pct"].map(lambda x: f"{x:.2f}%")
        tract_show["cum_population_share_pct"] = tract_show["cum_population_share_pct"].map(lambda x: f"{x:.2f}%")
        st.markdown("**Top tracts by population (within selected MSA counties)**")
        st.dataframe(tract_show.head(15), hide_index=True, use_container_width=True)

# Regression / predictive inversion
st.markdown("### Regression / Predictive Model (MSA Panel)")
model_result = fit_share_regression(scope, detail_msa)
if not model_result.get("ok"):
    st.info(f"Regression unavailable for {detail_msa}: {model_result.get('reason', 'insufficient data')}")
else:
    coeffs = model_result["coefficients"]
    beta_branch = float(coeffs.get("branch_share_pct", np.nan))

    r1, r2, r3 = st.columns(3)
    r1.metric("Model observations", f"{model_result.get('n_obs', 0):,}")
    r2.metric("R²", f"{model_result.get('r2', np.nan):.3f}")
    r3.metric("Beta (branch share)", f"{beta_branch:.3f}")

    coeff_df = pd.DataFrame(
        [{"feature": k, "coefficient": v} for k, v in coeffs.items()]
    )
    fig_coef = px.bar(
        coeff_df.sort_values("coefficient"),
        x="coefficient",
        y="feature",
        orientation="h",
        title=f"Model coefficients - {detail_msa}",
        color="coefficient",
        color_continuous_scale="RdBu",
    )
    st.plotly_chart(fig_coef, use_container_width=True)

    detail_current = scope[(scope["msa_name"] == detail_msa) & (scope["year"] == year_detail)].copy()
    target_detail = detail_current[
        detail_current["institution_name"].astype(str).map(_norm_inst) == _norm_inst(target_bank)
    ]

    if not target_detail.empty:
        cur_branch_share = float(target_detail.iloc[0]["branch_share_pct"])
        cur_dep_share = float(target_detail.iloc[0]["deposit_share_pct"])
        cur_branch_count = int(round(float(target_detail.iloc[0]["branch_count"])))
    else:
        cur_branch_share = 0.0
        cur_dep_share = 0.0
        cur_branch_count = 0

    if not gap_df.empty and detail_msa in gap_df["msa_name"].values:
        target_share_value = float(gap_df.loc[gap_df["msa_name"] == detail_msa, "target_deposit_share_pct"].iloc[0])
    elif target_mode_label == "Manual target":
        target_share_value = float(manual_target_share)
    else:
        target_share_value = min(95.0, cur_dep_share + float(margin_pct))

    req_share_reg = invert_regression_for_branch_share(target_share_value, model_result)
    curve_detail = fit_s_curve_logit(scope[scope["msa_name"] == detail_msa][["branch_share_pct", "deposit_share_pct"]])
    req_share_curve = invert_curve_for_branch_share(target_share_value, curve_detail)

    req_share_final = req_share_reg if np.isfinite(req_share_reg) else req_share_curve
    total_branches_detail = int(round(float(detail_current["total_branches"].max()))) if not detail_current.empty else 0
    req_branches_final = int(np.ceil(req_share_final / 100.0 * total_branches_detail)) if np.isfinite(req_share_final) and total_branches_detail > 0 else 0
    req_deficit = int(req_branches_final - cur_branch_count)

    inv1, inv2, inv3, inv4 = st.columns(4)
    inv1.metric("Target deposit share", f"{target_share_value:.2f}%")
    inv2.metric("Required branch share (reg)", f"{req_share_reg:.2f}%" if np.isfinite(req_share_reg) else "N/A")
    inv3.metric("Required branch share (S-curve)", f"{req_share_curve:.2f}%" if np.isfinite(req_share_curve) else "N/A")
    inv4.metric("Implied branch deficit", f"{req_deficit:+d}")

    st.caption(
        f"Current position in {detail_msa}: {cur_branch_share:.2f}% branch share, {cur_dep_share:.2f}% deposit share, "
        f"{cur_branch_count} branches."
    )
