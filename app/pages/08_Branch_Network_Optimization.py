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
    curve_confidence_band,
    classify_top5_posture,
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


def _fmt_pp(value: float | int | None, decimals: int = 2) -> str:
    v = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(v):
        return "N/A"
    return f"{float(v):+.{decimals}f} pp"


def _fmt_pct(value: float | int | None, decimals: int = 2) -> str:
    v = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(v):
        return "N/A"
    return f"{float(v):.{decimals}f}%"


def _safe_int(value: float | int | None, default: int = 0) -> int:
    v = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(v):
        return int(default)
    return int(round(float(v)))


def _confidence_text(conf: str) -> str:
    c = str(conf).strip().lower()
    if c == "high":
        return "High confidence"
    if c == "medium":
        return "Medium confidence"
    return "Low confidence"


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
        "Default target is to beat rank #5 by a configurable margin.",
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
    show_advanced_target_modes = st.toggle(
        "Advanced benchmarks",
        value=False,
        key="bno_show_advanced_target_modes",
        help="Enable optional rank-6 entry threshold targeting.",
    )
    target_mode_options = ["Beat #5 + margin (default top-5)", "Manual target"]
    if show_advanced_target_modes:
        target_mode_options.insert(1, "Beat #6 + margin (advanced)")
    target_mode_label = st.radio(
        "Target deposit share",
        target_mode_options,
        horizontal=False,
        index=0,
        key="bno_target_mode",
    )

if target_mode_label == "Beat #5 + margin (default top-5)":
    margin_rank_label = "#5"
elif target_mode_label == "Beat #6 + margin (advanced)":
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
    "Shows rank-5 positioning over time with both relative shares and absolute branch count context.",
    how_to_read=[
        "Buffer to rank-5 cutoff = target deposit share minus current rank-5 cutoff share.",
        "Positive buffer means above the top-5 threshold; negative means below.",
        "Absolute branch counts help separate target-bank footprint moves from total market footprint moves.",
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
    market_total_branches = float(pd.to_numeric(gs["total_branches"], errors="coerce").max()) if "total_branches" in gs.columns else np.nan
    bench_rows.append(
        {
            "year": int(year),
            "top5_cutoff_pct": top5_cut,
            "market_total_branches": market_total_branches,
            "num_banks": int(gs["institution_name"].nunique()),
        }
    )
bench_df = pd.DataFrame(bench_rows).sort_values("year")

if target_hist.empty:
    st.info(f"{target_bank} has no footprint in {focus_msa} for the selected scope.")
else:
    hist = target_hist.merge(bench_df, on="year", how="left")
    hist["top5_buffer_pp"] = pd.to_numeric(hist["deposit_share_pct"], errors="coerce") - pd.to_numeric(hist["top5_cutoff_pct"], errors="coerce")
    posture = classify_top5_posture(
        hist[["year", "deposit_rank", "deposit_share_pct", "branch_share_pct", "branch_count", "top5_cutoff_pct", "top5_buffer_pp"]]
        .rename(columns={"deposit_rank": "rank"})
    )

    start = hist.iloc[0]
    end = hist.iloc[-1]
    dep_change = float(end["deposit_share_pct"] - start["deposit_share_pct"])
    br_change = float(end["branch_share_pct"] - start["branch_share_pct"])
    rank_now = _safe_int(end["deposit_rank"], default=999)
    buffer_now = pd.to_numeric(pd.Series([end.get("top5_buffer_pp", np.nan)]), errors="coerce").iloc[0]
    buffer_change = pd.to_numeric(pd.Series([posture.get("top5_buffer_pp_change", np.nan)]), errors="coerce").iloc[0]
    years_in_top5 = _safe_int(posture.get("years_in_top5", 0))
    years_observed = max(1, _safe_int(posture.get("years_observed", len(hist))))
    top5_status_delta = "In top-5 now" if rank_now <= 5 else "Outside top-5 now"

    h1, h2, h3, h4, h5 = st.columns(5)
    h1.metric("Current deposit rank", f"{int(round(end['deposit_rank']))}")
    h2.metric("Deposit share change", f"{dep_change:+.2f} pp")
    h3.metric("Branch share change", f"{br_change:+.2f} pp")
    h4.metric(
        "Buffer to rank-5 cutoff",
        _fmt_pp(buffer_now),
        delta=_fmt_pp(buffer_change) if pd.notna(buffer_change) else "N/A",
    )
    h5.metric("Top-5 status history", f"{years_in_top5}/{years_observed} years", delta=top5_status_delta)

    posture_headline = str(posture.get("posture_headline", ""))
    posture_evidence = str(posture.get("posture_evidence", ""))
    posture_implication = str(posture.get("posture_implication", ""))
    posture_class = str(posture.get("posture_class", ""))
    summary_text = (
        f"**Headline:** {posture_headline}\n\n"
        f"**Evidence:** {posture_evidence}\n\n"
        f"**Implication:** {posture_implication}"
    )
    if posture_class in {"top5_retained_buffer_improving", "top5_recovered"}:
        st.success(summary_text)
    elif posture_class in {"outside_top5_losing_ground", "no_current_footprint"}:
        st.warning(summary_text)
    else:
        st.info(summary_text)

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
            y=pd.to_numeric(hist["branch_count"], errors="coerce"),
            mode="lines+markers",
            name=f"{target_bank} branch count",
            line=dict(color="#0f766e", width=2),
            yaxis="y2",
        )
    )
    fig_hist.add_trace(
        go.Scatter(
            x=hist["year"],
            y=pd.to_numeric(hist["market_total_branches"], errors="coerce"),
            mode="lines+markers",
            name="Market total branches (MSA)",
            line=dict(color="#475569", width=2, dash="dot"),
            yaxis="y2",
        )
    )
    fig_hist.update_layout(
        title=f"{focus_msa}: historical share context",
        xaxis_title="Year",
        yaxis_title="Share (%)",
        yaxis2=dict(
            title="Branch count",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        height=440,
    )
    fig_hist.update_xaxes(tickmode="linear", dtick=1, tickformat="d")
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
    rank_max = max(6, _safe_int(pd.to_numeric(hist["deposit_rank"], errors="coerce").max(), default=6))
    fig_rank.update_yaxes(
        autorange="reversed",
        title="Rank (1 = best)",
        tickmode="linear",
        tick0=1,
        dtick=1,
        range=[rank_max + 0.5, 0.5],
    )
    fig_rank.update_xaxes(tickmode="linear", dtick=1, tickformat="d")
    fig_rank.update_layout(title=f"{focus_msa}: {target_bank} rank trend", xaxis_title="Year", height=320)
    st.plotly_chart(fig_rank, use_container_width=True)
    st.caption("Rank movement reflects relative deposit-share position, not absolute market growth.")

    if scope["year"].nunique() <= 1:
        st.info("Historical trend requires multi-year SOD. Enable **Load historical SOD** in sidebar and reload.")

# ---------------------------------------------------------------------------
# Section A - S-Curve Scatter
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Section A - Branch Share vs Deposit Share (S-Curve)")
render_analysis_help(
    "S-Curve Scatter",
    "Structural context for each focus MSA: branch share vs deposit share relationship and trajectory through time.",
    how_to_read=[
        "Points above the parity line indicate deposit share above branch share (higher productivity).",
        "Use latest-year mode for executive readability; switch to pooled-years for denser structural context.",
        "Treat branch requirement outputs as low confidence when curve quality is weak.",
    ],
    limits=[
        "S-curve fit is empirical and directional; operational plans still need market-specific calibration.",
    ],
)

chart_msa = focus_msa
msa_scope = scope[scope["msa_name"] == chart_msa].copy()
sa1, sa2, sa3 = st.columns([1.0, 1.4, 1.9])
with sa1:
    st.text_input("MSA for detailed S-curve", value=chart_msa, disabled=True, key="bno_chart_msa_locked")
with sa2:
    s_curve_mode = st.radio(
        "S-curve mode",
        ["Latest year cross-section", "Pooled years (context)"],
        horizontal=False,
        key="bno_scurve_mode",
    )

msa_years = sorted(msa_scope["year"].dropna().astype(int).unique().tolist())
with sa3:
    if not msa_years:
        st.warning("No years available for selected MSA.")
        st.stop()
    if s_curve_mode == "Latest year cross-section" and len(msa_years) == 1:
        st.text_input("Time scrub", value=str(msa_years[0]), disabled=True, key="bno_year_scrub_single")
        year_scrub = int(msa_years[0])
    elif s_curve_mode == "Latest year cross-section":
        year_scrub = st.slider(
            "Time scrub",
            min_value=min(msa_years),
            max_value=max(msa_years),
            value=max(msa_years),
            step=1,
            key="bno_year_scrub",
        )
    else:
        year_scrub = int(max(msa_years))
        st.caption(f"Using pooled points from {min(msa_years)} to {max(msa_years)}.")

latest_cross = msa_scope[msa_scope["year"] == year_scrub].copy().sort_values("deposit_share_pct", ascending=False)
if s_curve_mode == "Latest year cross-section":
    chart_cross = latest_cross.copy()
    curve_input = chart_cross[["branch_share_pct", "deposit_share_pct"]]
    scatter_title = f"{chart_msa} | {year_scrub} cross-section"
else:
    chart_cross = msa_scope.copy().sort_values(["year", "deposit_share_pct"], ascending=[True, False])
    curve_input = chart_cross[["branch_share_pct", "deposit_share_pct"]]
    scatter_title = f"{chart_msa} | pooled years context ({min(msa_years)}-{max(msa_years)})"

if chart_cross.empty:
    st.warning("No points available for selected S-curve view.")
    st.stop()

label_source = latest_cross if not latest_cross.empty else chart_cross
label_defaults = label_source.head(8)["institution_name"].astype(str).tolist()
if target_bank in label_source["institution_name"].values and target_bank not in label_defaults:
    label_defaults = [target_bank] + label_defaults[:-1]

label_banks = st.multiselect(
    "Banks to label / trajectory",
    options=sorted(msa_scope["institution_name"].astype(str).unique().tolist()),
    default=[b for b in label_defaults if b in set(msa_scope["institution_name"].astype(str).tolist())],
    key="bno_label_banks",
)

curve_fit = fit_s_curve_logit(curve_input)
curve_conf = curve_confidence_band(curve_fit)

fig_scatter = go.Figure()
fig_scatter.add_trace(
    go.Scatter(
        x=chart_cross["branch_share_pct"],
        y=chart_cross["deposit_share_pct"],
        mode="markers",
        marker=dict(
            size=8,
            color=chart_cross["year"] if "year" in chart_cross.columns else "#94a3b8",
            opacity=0.65,
            colorscale="Blues" if "year" in chart_cross.columns else None,
            showscale=bool(s_curve_mode == "Pooled years (context)"),
            colorbar=dict(title="Year") if s_curve_mode == "Pooled years (context)" else None,
        ),
        name="All banks",
        customdata=np.stack([
            chart_cross["institution_name"],
            chart_cross["year"],
            chart_cross["branch_count"],
            chart_cross["deposits"] / 1e6,
            chart_cross["deposit_rank"],
        ], axis=-1),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Year: %{customdata[1]:.0f}<br>"
            "Branch share: %{x:.2f}%<br>"
            "Deposit share: %{y:.2f}%<br>"
            "Branches: %{customdata[2]:.0f}<br>"
            "Deposits: $%{customdata[3]:,.1f}M<br>"
            "Rank: %{customdata[4]:.0f}<extra></extra>"
        ),
    )
)

label_df = latest_cross[latest_cross["institution_name"].isin(label_banks)].copy()
if not label_df.empty:
    fig_scatter.add_trace(
        go.Scatter(
            x=label_df["branch_share_pct"],
            y=label_df["deposit_share_pct"],
            mode="markers+text",
            marker=dict(size=11, color="#0f6c8d", line=dict(width=1, color="#083a51")),
            text=label_df["institution_name"],
            textposition="top center",
            name=f"Selected banks ({year_scrub})",
            hoverinfo="skip",
        )
    )

if curve_fit.get("ok"):
    x_max = max(5.0, float(msa_scope["branch_share_pct"].max()) * 1.2)
    x_grid = np.linspace(0.0, min(100.0, x_max), 180)
    y_grid = [predict_deposit_share_from_curve(float(x), curve_fit) for x in x_grid]
    fig_scatter.add_trace(
        go.Scatter(
            x=x_grid,
            y=y_grid,
            mode="lines",
            line=dict(color="#ef4444", width=3),
            name=f"S-curve fit (R²={curve_fit.get('r2', np.nan):.2f}, {_confidence_text(curve_conf)})",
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
    title=scatter_title,
    xaxis_title="Branch share (%)",
    yaxis_title="Deposit share (%)",
    legend_title_text="Series",
    height=620,
)
st.plotly_chart(fig_scatter, use_container_width=True)

sm1, sm2, sm3, sm4 = st.columns(4)
sm1.metric("Points in view", f"{len(chart_cross):,}")
sm2.metric("Curve observations", f"{int(curve_fit.get('n_obs', 0)):,}" if curve_fit.get("ok") else "N/A")
sm3.metric("Curve R²", f"{curve_fit.get('r2', np.nan):.3f}" if curve_fit.get("ok") else "N/A")
sm4.metric("Curve confidence", _confidence_text(curve_conf))

cur_target = latest_cross[
    latest_cross["institution_name"].astype(str).map(_norm_inst) == _norm_inst(target_bank)
]
if not cur_target.empty:
    st.caption(
        f"{_fmt_pct(float(cur_target.iloc[0]['deposit_share_pct']), 2)} deposit share / "
        f"{_fmt_pct(float(cur_target.iloc[0]['branch_share_pct']), 2)} branch share "
        f"in {year_scrub if s_curve_mode == 'Latest year cross-section' else 'pooled latest year point'}."
    )
else:
    st.caption(f"{target_bank}: no footprint in selected MSA view.")

if curve_conf == "Low":
    st.warning("Structural signal is weak in this MSA/time scope; treat branch requirement estimates as low confidence.")
elif curve_conf == "Medium":
    st.info("Structural signal is moderate; use branch requirement estimates as directional and calibrate with local constraints.")
else:
    st.success("Structural signal is strong for this scope; branch requirement estimates are comparatively more reliable.")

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
        "Default target is beat rank #5 cutoff plus configured margin.",
        "Branch deficit > 0 implies required openings; < 0 implies branch surplus vs target.",
        "Top-5 now vs projected helps benchmark against evolving competitive cohort.",
        "Years-to-target uses the target bank's observed deposit-share trend in this MSA.",
    ],
    limits=[
        "Branch deficit is an as-of-latest-year equivalent count; it does not specify exact site locations.",
        "5-year projection is trend extrapolation from observed share trajectories, not a structural macro forecast.",
    ],
)

if target_mode_label == "Beat #5 + margin (default top-5)":
    mode_key = "beat_5th"
elif target_mode_label == "Beat #6 + margin (advanced)":
    mode_key = "beat_6th"
else:
    mode_key = "manual"

if mode_key == "beat_5th":
    st.caption("Target basis: beat current rank #5 deposit share plus configured margin.")
elif mode_key == "beat_6th":
    st.caption("Target basis: beat current rank #6 deposit share plus configured margin (advanced mode).")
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
    if "curve_confidence_band" not in gap_df.columns:
        gap_df["curve_confidence_band"] = "Low"
    if "top5_buffer_pp_current" not in gap_df.columns:
        gap_df["top5_buffer_pp_current"] = np.nan
    if "top5_buffer_pp_change" not in gap_df.columns:
        gap_df["top5_buffer_pp_change"] = np.nan
    if "years_in_top5" not in gap_df.columns:
        gap_df["years_in_top5"] = 0
    if "years_observed" not in gap_df.columns:
        gap_df["years_observed"] = 0
    if "posture_class" not in gap_df.columns:
        gap_df["posture_class"] = "insufficient_history"
    if "posture_headline" not in gap_df.columns:
        gap_df["posture_headline"] = "Limited historical context."
    if "posture_evidence" not in gap_df.columns:
        gap_df["posture_evidence"] = "No trend evidence available."
    if "posture_implication" not in gap_df.columns:
        gap_df["posture_implication"] = "Use point-in-time signal only."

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
        "years_in_top5",
        "years_observed",
        "top5_buffer_pp_current",
        "top5_buffer_pp_change",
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
        "curve_confidence_band",
        "required_branch_method",
        "posture_headline",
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
    display["top5_buffer_pp_current"] = pd.to_numeric(display["top5_buffer_pp_current"], errors="coerce").map(
        lambda x: f"{x:+.2f} pp" if pd.notna(x) else "N/A"
    )
    display["top5_buffer_pp_change"] = pd.to_numeric(display["top5_buffer_pp_change"], errors="coerce").map(
        lambda x: f"{x:+.2f} pp" if pd.notna(x) else "N/A"
    )
    display["years_in_top5"] = pd.to_numeric(display["years_in_top5"], errors="coerce").fillna(0).astype(int)
    display["years_observed"] = pd.to_numeric(display["years_observed"], errors="coerce").fillna(0).astype(int)
    display["years_in_top5"] = display["years_in_top5"].astype(str) + "/" + display["years_observed"].astype(str)
    display = display.drop(columns=["years_observed"])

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
        lambda x: (
            "S-curve inversion"
            if str(x) == "s_curve"
            else (
                "At-target tolerance"
                if str(x) == "at_target_tolerance"
                else ("Proportional fallback" if str(x) == "proportional_fallback" else "N/A")
            )
        )
    )

    st.dataframe(display, hide_index=True, use_container_width=True)
    export_button(gap_df, "branch_network_gap_analysis.csv", "Export Gap Analysis")

    focus_gap = gap_df[gap_df["msa_name"] == focus_msa]
    if not focus_gap.empty:
        fr = focus_gap.iloc[0]
        deficit_raw = pd.to_numeric(pd.Series([fr.get("branch_deficit", np.nan)]), errors="coerce").iloc[0]
        deficit_known = pd.notna(deficit_raw)
        deficit = int(round(float(deficit_raw))) if deficit_known else 0
        current_rank = _safe_int(fr.get("current_rank", np.nan), default=999)
        years_est = pd.to_numeric(pd.Series([fr.get("years_to_target_at_trend", np.nan)]), errors="coerce").iloc[0]
        current_dep = pd.to_numeric(pd.Series([fr.get("current_deposit_share_pct", np.nan)]), errors="coerce").iloc[0]
        target_dep = pd.to_numeric(pd.Series([fr.get("target_deposit_share_pct", np.nan)]), errors="coerce").iloc[0]
        buffer_now = pd.to_numeric(pd.Series([fr.get("top5_buffer_pp_current", np.nan)]), errors="coerce").iloc[0]
        buffer_change = pd.to_numeric(pd.Series([fr.get("top5_buffer_pp_change", np.nan)]), errors="coerce").iloc[0]
        years_in_top5 = _safe_int(fr.get("years_in_top5", np.nan), default=0)
        years_observed = max(1, _safe_int(fr.get("years_observed", np.nan), default=1))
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
        method_txt = (
            "S-curve inversion"
            if method == "s_curve"
            else ("at-target tolerance" if method == "at_target_tolerance" else "proportional fallback")
        )
        curve_r2 = pd.to_numeric(pd.Series([fr.get("curve_r2", np.nan)]), errors="coerce").iloc[0]
        curve_txt = f"{curve_r2:.2f}" if pd.notna(curve_r2) else "N/A"
        curve_conf_focus = _confidence_text(str(fr.get("curve_confidence_band", "Low")))
        posture_headline = str(fr.get("posture_headline", ""))
        posture_evidence = str(fr.get("posture_evidence", ""))
        posture_implication = str(fr.get("posture_implication", ""))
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
        st.markdown(
            f"**Focus MSA summary ({focus_msa})**\n\n"
            f"**Headline:** {posture_headline if posture_headline else 'No posture headline available.'}\n\n"
            f"**Evidence:** rank **#{current_rank}**, top-5 history **{years_in_top5}/{years_observed} years**, "
            f"current buffer to rank-5 cutoff **{_fmt_pp(buffer_now)}**, buffer change **{_fmt_pp(buffer_change)}**.\n\n"
            f"**Implication:** {posture_implication if posture_implication else 'Use directional signal only.'}"
        )
        msg = (
            f"For **{focus_msa}**, **{target_bank}** currently {delta_txt} to meet the target deposit share "
            f"(**{target_dep_txt}**, basis: **{basis_txt}**). Current deposit share: **{current_dep_txt}**. "
            f"Branch requirement method: **{method_txt}** (S-curve R²: **{curve_txt}**, confidence: **{curve_conf_focus}**). "
            f"This is an as-of-now equivalence; exact site placement is not solved in this section. "
            f"Expected timing: **{years_txt}**."
        )
        if str(fr.get("curve_confidence_band", "Low")).lower() == "low":
            st.warning(f"{msg} Structural signal is weak; treat branch requirement as low confidence.")
        else:
            st.info(msg)

# ---------------------------------------------------------------------------
# Section C - Executive decision support
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Section C - Execution Risk & Market Frictions")
render_analysis_help(
    "Execution Risk & Market Frictions",
    "How hard is this MSA to penetrate and defend? Executive summary first, detailed diagnostics below.",
    how_to_read=[
        "Concentration + stability indicate how sticky incumbent positions are.",
        "Dispersion indicates operational effort needed to reach population coverage targets.",
        "Model confidence indicates how much to trust branch-requirement estimates without extra calibration.",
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

detail_msa = focus_msa
ec1, ec2 = st.columns([1.2, 2.2])
with ec1:
    st.text_input("MSA detail view", value=detail_msa, disabled=True, key="bno_detail_msa_locked")
    coverage_target = st.slider("Coverage target (%)", min_value=40, max_value=95, value=80, step=5, key="bno_cov_target")
with ec2:
    st.caption("Executive question: How hard is it to gain and defend top-5 position in this market?")

msa_row = landscape[landscape["msa_name"] == detail_msa]
focus_gap = gap_df[gap_df["msa_name"] == detail_msa] if "gap_df" in locals() and isinstance(gap_df, pd.DataFrame) else pd.DataFrame()
year_detail = int(scope[scope["msa_name"] == detail_msa]["year"].max())
tract_snapshot = _load_tract_snapshot(cfg.get("state", ""), year_detail)
coverage = compute_geographic_coverage(
    county_market_df=county_scope,
    msa_name=detail_msa,
    year=year_detail,
    coverage_target_pct=float(coverage_target),
    tract_df=tract_snapshot,
)
coverage_summary = coverage.get("summary", {})

if not msa_row.empty:
    r = msa_row.iloc[0]
    hhi_val = pd.to_numeric(pd.Series([r.get("hhi", np.nan)]), errors="coerce").iloc[0]
    churn_val = pd.to_numeric(pd.Series([r.get("top5_churn_rate", np.nan)]), errors="coerce").iloc[0]
    stability_val = pd.to_numeric(pd.Series([r.get("mean_abs_share_change_pct", np.nan)]), errors="coerce").iloc[0]
    dispersion_label = str(coverage_summary.get("dispersion_label", "N/A"))
    counties_needed = _safe_int(coverage_summary.get("counties_needed", np.nan), default=0)
    counties_total = _safe_int(coverage_summary.get("counties_total", np.nan), default=0)

    if pd.notna(hhi_val):
        concentration_signal = "High concentration" if hhi_val >= 2500 else ("Moderate concentration" if hhi_val >= 1500 else "Low concentration")
    else:
        concentration_signal = "N/A"

    if pd.notna(churn_val) and pd.notna(stability_val):
        if churn_val <= 0.15 and stability_val <= 0.6:
            churn_signal = "Stable competitive set"
        elif churn_val >= 0.35 or stability_val >= 1.5:
            churn_signal = "High churn/instability"
        else:
            churn_signal = "Mixed stability"
    else:
        churn_signal = "N/A"

    curve_conf_focus = "Low"
    if not focus_gap.empty:
        curve_conf_focus = str(focus_gap.iloc[0].get("curve_confidence_band", "Low"))

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Concentration signal", concentration_signal, delta=f"HHI {hhi_val:.0f}" if pd.notna(hhi_val) else "N/A")
    s2.metric(
        "Competitive stability",
        churn_signal,
        delta=(
            f"Top-5 churn {float(churn_val)*100:.1f}%"
            if pd.notna(churn_val)
            else "N/A"
        ),
    )
    s3.metric(
        "Geographic coverage effort",
        dispersion_label,
        delta=f"{counties_needed}/{counties_total} counties for {int(coverage_target)}% pop" if counties_total > 0 else "N/A",
    )
    s4.metric("Model confidence signal", _confidence_text(curve_conf_focus))

with st.expander("Detailed Market Friction Table", expanded=False):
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
    landscape_display = landscape[display_cols].copy().sort_values("switching_difficulty_index", ascending=False)
    landscape_display["top5_churn_rate"] = pd.to_numeric(landscape_display["top5_churn_rate"], errors="coerce").map(
        lambda x: f"{x*100:.1f}%" if pd.notna(x) else "N/A"
    )
    landscape_display["hhi"] = pd.to_numeric(landscape_display["hhi"], errors="coerce").map(lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A")
    landscape_display["branches_per_10k"] = pd.to_numeric(landscape_display["branches_per_10k"], errors="coerce").map(
        lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"
    )
    landscape_display["msa_population"] = pd.to_numeric(landscape_display["msa_population"], errors="coerce").map(
        lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A"
    )
    landscape_display["msa_median_income"] = pd.to_numeric(landscape_display["msa_median_income"], errors="coerce").map(
        lambda x: _fmt_money_compact(x) if pd.notna(x) else "N/A"
    )
    st.dataframe(landscape_display, hide_index=True, use_container_width=True)
    export_button(landscape, "branch_network_competitive_landscape.csv", "Export Competitive Landscape")

with st.expander("Geographic Coverage Diagnostics", expanded=False):
    if coverage_summary:
        gc1, gc2, gc3, gc4 = st.columns(4)
        gc1.metric("Counties needed", f"{coverage_summary.get('counties_needed', 0)}/{coverage_summary.get('counties_total', 0)}")
        gc2.metric("Branches in core counties", f"{coverage_summary.get('branches_in_needed_counties', 0):,}")
        gc3.metric("Dispersion", coverage_summary.get("dispersion_label", "N/A"))
        gc4.metric("Population coverage target", f"{coverage_summary.get('coverage_target_pct', 0):.0f}%")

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
    else:
        st.info("Coverage diagnostics unavailable for current filters.")

with st.expander("Regression / Predictive Inversion Diagnostics", expanded=False):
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

        coeff_df = pd.DataFrame([{"feature": k, "coefficient": v} for k, v in coeffs.items()])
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
