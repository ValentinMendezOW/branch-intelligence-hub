"""Page 4: De Novo Branch Financial Forecasting."""

import inspect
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

from shared_components import (
    setup_page, require_data, get_data, get_cfg,
    export_button, load_multi_year_sod, render_analysis_help,
)

setup_page("De Novo Forecast")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">De Novo Branch Financial Forecast</p>', unsafe_allow_html=True)
st.caption(f"Target: **{cfg['target_bank']}** | State: **{cfg['state']}**")

st.markdown("""
**Goal**: Given a proposed branch location, predict the 5-year deposit trajectory with
uncertainty bands, top drivers, comparable branches, and gross vs net (cannibalization-adjusted) estimates.

**Model**: Two-stage: (a) Steady-state yr-5 deposits from GBM on trade-area features;
(b) Ramp-up curve calibrated from historical de novo openings.
""")

from branch_hub.models.denovo import DeNovoModel
from branch_hub.backtests.denovo_backtest import run_denovo_backtest
from branch_hub.collectors.tract_demographics import TractDemographicsCollector, DEFAULT_TRACT_DEMO_PATH

branches = data["branches"]
sod = data.get("sod_filtered", data.get("sod", pd.DataFrame()))
demographics = data["demographics"]
DEFAULT_DENOVO_DEPOSIT_CAP_MILLIONS = 25.0
DEFAULT_DEMOGRAPHIC_FEATURE_YEAR = 2026
DEMOGRAPHIC_MODE_OPTIONS = {
    "Static Snapshot (legacy)": "static",
    "Historical County-Year Features (2016-2026)": "historical_county",
    "Historical County + Tract Features (2016-2026)": "historical_tract",
}


def _fmt_money(value: float) -> str:
    return f"${value/1e6:.1f}M" if pd.notna(value) else "N/A"


_FEATURE_LABELS = {
    "ta_population": "Trade-Area Population",
    "ta_households": "Trade-Area Households",
    "ta_median_income": "Trade-Area Median Income",
    "ta_competitor_count": "Competitor Branches in Trade Area",
    "ta_total_branches": "Total Branches in Trade Area",
    "ta_hhi": "Trade-Area HHI",
    "ta_dist_weighted_intensity": "Distance-Weighted Competitive Intensity",
    "ta_total_deposits": "Trade-Area Deposits",
    "hist_county_population": "Historical County Population (as-of year)",
    "hist_county_median_income": "Historical County Median Household Income (as-of year)",
    "hist_county_avg_household_income": "Historical County Average Household Income (as-of year)",
    "hist_county_population_growth_1y": "County Population Growth (1Y)",
    "hist_county_population_growth_3y": "County Population Growth (3Y)",
    "hist_county_median_income_growth_1y": "County Median Income Growth (1Y)",
    "hist_county_median_income_growth_3y": "County Median Income Growth (3Y)",
    "hist_tract_population": "Historical Tract Population (as-of year)",
    "hist_tract_median_income": "Historical Tract Median Household Income (as-of year)",
    "hist_tract_avg_household_income": "Historical Tract Average Household Income (as-of year)",
}


def _pretty_feature(name: str) -> str:
    return _FEATURE_LABELS.get(name, str(name).replace("_", " ").title())


def _fmt_number(value) -> str:
    if pd.isna(value):
        return "N/A"
    v = float(value)
    if abs(v) >= 1_000_000:
        return f"{v:,.2f}"
    if abs(v) >= 1_000:
        return f"{v:,.2f}"
    return f"{v:.2f}"


def _supports_parameter(func, param_name: str) -> bool:
    try:
        return param_name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _build_denovo_model(
    branches_df: pd.DataFrame,
    sod_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    target_bank: str,
    trade_area_radius: float,
    temporal_demo_provider,
    feature_year: int | None,
    use_tract_features: bool,
    state_name: str,
):
    kwargs = {}
    if _supports_parameter(DeNovoModel.__init__, "temporal_demo_provider"):
        kwargs["temporal_demo_provider"] = temporal_demo_provider
    if _supports_parameter(DeNovoModel.__init__, "feature_year"):
        kwargs["feature_year"] = feature_year if temporal_demo_provider is not None else None
    if _supports_parameter(DeNovoModel.__init__, "use_tract_features"):
        kwargs["use_tract_features"] = use_tract_features
    if _supports_parameter(DeNovoModel.__init__, "state_name"):
        kwargs["state_name"] = state_name
    return DeNovoModel(
        branches_df,
        sod_df,
        demographics_df,
        target_bank,
        trade_area_radius,
        **kwargs,
    )


def _forecast_with_optional_year(model: DeNovoModel, latitude: float, longitude: float, feature_year: int | None):
    if feature_year is not None and _supports_parameter(model.forecast, "feature_year"):
        return model.forecast(latitude, longitude, feature_year=feature_year)
    return model.forecast(latitude, longitude)


def _render_forecast_output(fc: dict, title: str):
    if "error" in fc:
        st.error(fc["error"])
        return

    st.markdown(f"### {title}")
    traj = fc["trajectory"]
    fy = fc.get("feature_year")
    if fy:
        mode_txt = "Projected" if int(fy) >= 2027 else "Historical/Actual"
        st.caption(f"Feature year used: **{fy}** ({mode_txt} demographic inputs)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Yr-1 P50", _fmt_money(traj[1]["p50"]))
    c2.metric("Yr-2 P50", _fmt_money(traj[2]["p50"]))
    c3.metric("Yr-3 P50", _fmt_money(traj[3]["p50"]))
    c4.metric("Yr-5 Steady State", _fmt_money(fc["steady_state_yr5"]))

    # Bank-performance grounding details
    st.markdown("#### Target Bank Performance Grounding")
    cal = fc.get("calibration", {})
    stats = fc.get("target_bank_stats", {})
    gc1, gc2, gc3 = st.columns(3)
    gc1.metric("Raw Yr-5 (Model)", _fmt_money(cal.get("raw_yr5", fc.get("raw_steady_state_yr5", np.nan))))
    gc2.metric("Calibrated Yr-5", _fmt_money(cal.get("calibrated_yr5", fc["steady_state_yr5"])))
    gc3.metric("Context Weight", f"{cal.get('context_weight', 0) * 100:.0f}%")

    if stats:
        s1, s2, s3 = st.columns(3)
        s4, s5, s6 = st.columns(3)
        s1.metric("Target Avg", _fmt_money(stats.get("mean", np.nan)))
        s2.metric("Target Median", _fmt_money(stats.get("median", np.nan)))
        s3.metric("Target Std Dev", _fmt_money(stats.get("std", np.nan)))
        s4.metric("Target Min", _fmt_money(stats.get("min", np.nan)))
        s5.metric("Target Max", _fmt_money(stats.get("max", np.nan)))
        s6.metric("Target Variance (M$^2)", f"{stats.get('variance', np.nan)/1e12:,.2f}")

    # Cannibalization
    cann = fc["cannibalization"]
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Gross Deposits (Yr5)", _fmt_money(cann["gross_deposits"]))
    sc2.metric("Cannibalized", _fmt_money(cann["cannibalized"]))
    sc3.metric("Net Incremental", _fmt_money(cann["net_incremental"]))

    # Trajectory chart with uncertainty bands
    years = list(traj.keys())
    p50s = [traj[y]["p50"] / 1e6 for y in years]
    p10s = [traj[y]["p10"] / 1e6 for y in years]
    p90s = [traj[y]["p90"] / 1e6 for y in years]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=p90s, mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(
        x=years, y=p10s, mode="lines", fill="tonexty",
        fillcolor="rgba(46, 134, 193, 0.2)", line=dict(width=0), name="P10-P90 Band",
    ))
    fig.add_trace(go.Scatter(x=years, y=p50s, mode="lines+markers", name="P50 (Median)", line=dict(color="#2e86c1", width=3)))
    fig.update_layout(
        title="5-Year Deposit Trajectory",
        xaxis_title="Year", yaxis_title="Deposits ($M)",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Feature values used in forecast
    feat_vals = fc.get("feature_values", {})
    if feat_vals:
        st.subheader("Forecast Variables Used")
        raw_vals = pd.to_numeric(pd.Series(list(feat_vals.values())), errors="coerce")
        if raw_vals.notna().any() and float(raw_vals.abs().max()) == 0:
            st.warning(
                "All forecast input variables are currently zero for this point. "
                "This typically means the location is outside covered branch/demographic areas."
            )
        feat_df = pd.DataFrame({
            "Variable": [_pretty_feature(k) for k in feat_vals.keys()],
            "Value": list(feat_vals.values()),
        })
        feat_df["Value"] = feat_df["Value"].apply(_fmt_number)
        st.dataframe(feat_df, hide_index=True, use_container_width=True)

    # Top drivers
    st.subheader("Top Drivers")
    drivers = fc.get("top_drivers", [])
    if drivers:
        for feat, imp in drivers:
            st.markdown(f"- **{_pretty_feature(feat)}**: importance {imp:.3f}")

    # Comparable branches
    st.subheader("Comparable Branches")
    comps = fc.get("comparables", pd.DataFrame())
    if not comps.empty:
        st.dataframe(comps, hide_index=True, use_container_width=True)

# --- Train model ---
st.subheader("1. Train Steady-State Model")
render_analysis_help(
    "De Novo Steady-State Training",
    "Fits the year-5 steady-state deposit model used as the anchor for full 5-year trajectories.",
    how_to_read=[
        "Training R² indicates fit on historical branches.",
        "Feature importance highlights influential site and trade-area factors.",
    ],
    limits=[
        "This is predictive, not causal; external shocks and timing effects are not explicitly modeled.",
    ],
)

tm1, tm2 = st.columns(2)
with tm1:
    dn_feature_mode_label = st.selectbox(
        "Independent Variable Mode",
        list(DEMOGRAPHIC_MODE_OPTIONS.keys()),
        key="dn_feature_mode_label",
        help="Historical modes use as-of-year demographics from the tract dataset to reduce temporal leakage.",
    )
with tm2:
    dn_feature_year = st.slider(
        "As-of Year for Features",
        min_value=2016,
        max_value=2031,
        value=DEFAULT_DEMOGRAPHIC_FEATURE_YEAR,
        step=1,
        key="dn_feature_year",
        help="2031 uses projected demographics for forward scenario analysis.",
    )
feature_mode = DEMOGRAPHIC_MODE_OPTIONS[dn_feature_mode_label]
if dn_feature_year >= 2027:
    st.caption("Using projected demographic scenario inputs for feature construction.")

if st.button("Train De Novo Model", type="primary"):
    with st.spinner("Training de novo forecasting model..."):
        temporal_provider = (
            TractDemographicsCollector(str(DEFAULT_TRACT_DEMO_PATH))
            if feature_mode in {"historical_county", "historical_tract"}
            else None
        )
        model = _build_denovo_model(
            branches,
            sod,
            demographics,
            cfg["target_bank"],
            cfg["ta_radius"],
            temporal_provider,
            dn_feature_year,
            feature_mode == "historical_tract",
            cfg["state"],
        )
        result = model.train()
        st.session_state["dn_model"] = model
        st.session_state["dn_train"] = result
        st.session_state["dn_train_feature_mode"] = feature_mode
        st.session_state["dn_train_feature_year"] = dn_feature_year

if "dn_train" in st.session_state:
    res = st.session_state["dn_train"]
    if "error" in res:
        st.error(res["error"])
    else:
        c1, c2 = st.columns(2)
        c1.metric("Training R²", f"{res['r2']:.3f}")
        c2.metric("Training Samples", f"{res['n_train']:,}")
        t_stats = res.get("target_bank_stats", {})
        if t_stats:
            st.caption(
                "Bank context for calibration: "
                f"n={t_stats.get('n_branches', 0)}, "
                f"mean={_fmt_money(t_stats.get('mean', np.nan))}, "
                f"median={_fmt_money(t_stats.get('median', np.nan))}"
            )

        imp = res.get("importances", {})
        if imp:
            imp_df = pd.DataFrame(sorted(imp.items(), key=lambda x: -x[1]), columns=["Feature", "Importance"])
            fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h", title="Feature Importance")
            st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"Trained mode: **{st.session_state.get('dn_train_feature_mode', 'static')}**, "
            f"feature year: **{st.session_state.get('dn_train_feature_year', 'N/A')}**"
        )

# --- Forecast for a location ---
st.markdown("---")
st.subheader("2. Forecast for a Proposed Location")
render_analysis_help(
    "Location Forecast",
    "Projects deposit ramp-up, uncertainty bands, cannibalization impact, and nearest comparables for a proposed site.",
    how_to_read=[
        "Use Yr-5 Net Incremental as the key viability signal.",
        "P10/P90 bands represent model uncertainty around the median trajectory.",
    ],
    limits=[
        "Uncertainty bands are model-based and do not include macro regime shifts.",
    ],
)

if "dn_model" not in st.session_state:
    st.info("Train the model first.")
    st.stop()

model = st.session_state["dn_model"]

forecast_feature_year = st.slider(
    "Forecast Demographic Scenario Year",
    min_value=2016,
    max_value=2031,
    value=int(st.session_state.get("dn_train_feature_year", DEFAULT_DEMOGRAPHIC_FEATURE_YEAR)),
    step=1,
    key="dn_forecast_feature_year",
    help="Controls historical/projected independent variables used at forecast time.",
)
if forecast_feature_year >= 2027:
    st.caption("Forecast is using projected tract/county demographics.")

default_scope = branches.dropna(subset=["latitude", "longitude"])
target_scope = default_scope[
    default_scope["institution_name"].str.contains(cfg["target_bank"], case=False, na=False)
]
if not target_scope.empty:
    default_scope = target_scope
default_lat = float(default_scope["latitude"].median()) if not default_scope.empty else 40.7128
default_lon = float(default_scope["longitude"].median()) if not default_scope.empty else -74.0060
if (
    "dn_lat" not in st.session_state
    or st.session_state.get("dn_defaults_state") != cfg["state"]
    or st.session_state.get("dn_defaults_bank") != cfg["target_bank"]
):
    st.session_state["dn_lat"] = default_lat
    st.session_state["dn_lon"] = default_lon
    st.session_state["dn_defaults_state"] = cfg["state"]
    st.session_state["dn_defaults_bank"] = cfg["target_bank"]

tab_coords, tab_county = st.tabs(["Coordinate Forecast", "County Forecast"])

with tab_coords:
    c1, c2 = st.columns(2)
    with c1:
        lat = st.number_input("Latitude", format="%.4f", key="dn_lat")
    with c2:
        lon = st.number_input("Longitude", format="%.4f", key="dn_lon")

    if st.button("Generate Coordinate Forecast"):
        with st.spinner("Generating 5-year forecast..."):
            forecast = _forecast_with_optional_year(model, lat, lon, forecast_feature_year)
            st.session_state["dn_forecast_coords"] = forecast

    if "dn_forecast_coords" in st.session_state:
        _render_forecast_output(st.session_state["dn_forecast_coords"], "Coordinate Forecast Card")

with tab_county:
    render_analysis_help(
        "County-Based Forecast",
        "Select a county to auto-build a forecast from county-centered inputs using the same model and bank-specific calibration.",
        how_to_read=[
            "County forecast uses the median latitude/longitude of branches in the selected county.",
            "Displayed forecast variables are the exact model inputs for that county-centered point.",
        ],
        limits=[
            "County-centroid approximation is a screening tool and not a substitute for site-specific coordinates.",
        ],
    )
    county_options = sorted([c for c in branches["county"].dropna().astype(str).unique().tolist() if c])
    if not county_options:
        st.warning("No county options available.")
    else:
        selected_county = st.selectbox("County", county_options, key="dn_county_select")
        county_branches = branches[branches["county"] == selected_county].dropna(subset=["latitude", "longitude"])
        if county_branches.empty:
            st.warning("Selected county has no geocoded branches to compute a centroid.")
        else:
            centroid_lat = float(county_branches["latitude"].median())
            centroid_lon = float(county_branches["longitude"].median())
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric("County Branches", f"{len(county_branches):,}")
            cc2.metric("Centroid Latitude", f"{centroid_lat:.4f}")
            cc3.metric("Centroid Longitude", f"{centroid_lon:.4f}")

            if st.button("Generate County Forecast"):
                with st.spinner("Generating county-centered forecast..."):
                    fc = _forecast_with_optional_year(model, centroid_lat, centroid_lon, forecast_feature_year)
                    fc["selected_county"] = selected_county
                    fc["selected_county_centroid"] = {"latitude": centroid_lat, "longitude": centroid_lon}
                    st.session_state["dn_forecast_county"] = fc

            if "dn_forecast_county" in st.session_state:
                fc = st.session_state["dn_forecast_county"]
                if fc.get("selected_county") == selected_county:
                    st.caption(f"County forecast for **{selected_county}** (centroid-based)")
                _render_forecast_output(fc, "County Forecast Card")

# --- Backtest ---
st.markdown("---")
st.subheader("3. De Novo Backtest")
render_analysis_help(
    "De Novo Backtest",
    "Evaluates historical de novo openings by comparing predicted and realized deposit outcomes.",
    how_to_read=[
        "MAPE captures percentage error; MAE captures dollar error.",
        "Bias indicates systematic over/under prediction direction.",
    ],
    limits=[
        "Historical de novo identification is heuristic-based and may miss edge cases.",
        "Default first-year deposit cap is $25M. This helps reduce false de novo detections caused by acquisitions or branch consolidations that transfer a large deposit base on day one.",
    ],
)

st.markdown("""
**Methodology**: Identify historical de novo openings, predict their deposits using
the model, and compare against actual outcomes.
""")

bt1, bt2 = st.columns(2)
with bt1:
    bt_mode_label = st.selectbox(
        "Backtest Independent Variable Mode",
        list(DEMOGRAPHIC_MODE_OPTIONS.keys()),
        index=1,
        key="dn_bt_mode_label",
        help="Historical modes use as-of-year independent variables by opening year.",
    )
with bt2:
    bt_rolling = st.checkbox(
        "Rolling As-of-Year Backtest",
        value=True,
        key="dn_bt_rolling",
        help="Train one model per opening year using only information available up to that year.",
    )
bt_mode = DEMOGRAPHIC_MODE_OPTIONS[bt_mode_label]

apply_deposit_cap = st.checkbox(
    "Apply first-year deposit cap filter",
    value=True,
    key="dn_bt_apply_deposit_cap",
    help="When enabled, candidate de novo openings above the selected first-year deposit threshold are excluded.",
)
deposit_cap_millions = st.number_input(
    "Max first-year deposits for detected de novos ($M)",
    min_value=1.0,
    max_value=500.0,
    value=DEFAULT_DENOVO_DEPOSIT_CAP_MILLIONS,
    step=1.0,
    key="dn_bt_deposit_cap_millions",
    disabled=not apply_deposit_cap,
)
selected_deposit_cap = float(deposit_cap_millions) * 1_000_000 if apply_deposit_cap else None
if selected_deposit_cap is None:
    st.caption("Current de novo filter: no first-year deposit cap.")
else:
    st.caption(f"Current de novo filter: first-year deposits <= ${selected_deposit_cap:,.0f}.")

if st.button("Run De Novo Backtest"):
    with st.spinner("Loading multi-year SOD and running backtest..."):
        hist_start = int(cfg.get("hist_start_year", 2020))
        hist_end = int(cfg.get("hist_end_year", data.get("sod_year", data["sod"]["year"].max())))
        if bt_rolling or bt_mode in {"historical_county", "historical_tract"}:
            hist_start = min(hist_start, 2016)
        multi_year = load_multi_year_sod(cfg["state"], start_year=hist_start, end_year=hist_end)
        bt = run_denovo_backtest(
            branches, sod, multi_year, demographics,
            target_bank=cfg["target_bank"],
            trade_area_radius=cfg["ta_radius"],
            max_first_year_deposits=selected_deposit_cap,
            demographic_mode=bt_mode,
            tract_demographics_path=str(DEFAULT_TRACT_DEMO_PATH),
            rolling_backtest=bt_rolling,
            state_name=cfg["state"],
        )
        st.session_state["dn_backtest"] = bt

if "dn_backtest" in st.session_state:
    bt = st.session_state["dn_backtest"]
    if bt["status"] != "success":
        st.warning(bt.get("message", "Backtest could not complete"))
    else:
        met = bt["metrics"]
        st.markdown(f"**{bt['n_denovos']}** de novo openings detected, **{bt['n_predicted']}** predicted.")
        st.caption(
            f"Backtest mode: **{bt.get('demographic_mode', 'static')}** | "
            f"Rolling: **{bt.get('rolling_backtest', False)}**"
        )

        cols = st.columns(4)
        for i, (key, val) in enumerate(met.items()):
            if i < 4:
                label = key.replace("_", " ").title()
                if "mape" in key or "log_mape" in key:
                    cols[i % 4].metric(label, f"{val:.1f}%")
                elif "mae" in key or "bias" in key:
                    cols[i % 4].metric(label, f"${val/1e6:.2f}M")
                elif "n_" in key:
                    cols[i % 4].metric(label, f"{val}")

        # Prediction vs actual scatter
        preds = bt["predictions"]
        for yr_label, pred_col, actual_col in [("Year 1", "predicted_yr1", "actual_yr1"),
                                                 ("Year 2", "predicted_yr2", "actual_yr2")]:
            mask = preds[pred_col].notna() & preds[actual_col].notna()
            if mask.sum() >= 3:
                fig = px.scatter(
                    preds[mask], x=actual_col, y=pred_col,
                    hover_name="branch_name",
                    title=f"{yr_label}: Predicted vs Actual Deposits",
                    labels={actual_col: "Actual ($)", pred_col: "Predicted ($)"},
                )
                max_val = max(preds.loc[mask, actual_col].max(), preds.loc[mask, pred_col].max())
                fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="gray"))
                st.plotly_chart(fig, use_container_width=True)

        train_df = bt.get("train_result", pd.DataFrame())
        if isinstance(train_df, pd.DataFrame) and not train_df.empty:
            st.subheader("Training by As-of Year")
            st.dataframe(train_df, hide_index=True, use_container_width=True)

        export_button(preds, "denovo_backtest.csv", "Export Backtest Results")
