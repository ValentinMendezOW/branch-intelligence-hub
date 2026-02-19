"""Page 6: Deposit Analysis — maturity, cohorts, per-capita, regression, historical."""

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
    setup_page, require_data, get_data, get_cfg, export_button,
    load_multi_year_sod, render_analysis_help,
)

setup_page("Deposit Analysis")
require_data()
data = get_data()
cfg = get_cfg()

st.markdown('<p class="main-header">Deposit Analysis</p>', unsafe_allow_html=True)
st.caption(f"State: **{cfg['state']}** | Target Bank: **{cfg['target_bank']}**")

sod = data.get("sod_filtered", data.get("sod", pd.DataFrame()))
branches = data["branches"]
demographics = data.get("demographics", pd.DataFrame())
multi_year_sod = data.get("multi_year_sod", pd.DataFrame())
target_bank = cfg["target_bank"]

if sod.empty:
    st.warning("No SOD data available. Load data from the sidebar first.")
    st.stop()

from branch_hub.analysis.deposits import (
    apply_maturity_filters, maturity_scatter, maturity_curve,
    cohort_analysis, detect_acquisitions, per_capita_analysis,
    run_county_regression, run_branch_regression,
    age_deposits_diagnostic, create_panel_dataset,
)


def _ensure_age(df: pd.DataFrame) -> pd.DataFrame:
    """Add branch_age_years if missing."""
    out = df.copy()
    if "branch_age_years" not in out.columns and "year_opened" in out.columns:
        out["branch_age_years"] = 2024 - out["year_opened"]
    return out


def _county_col(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize county column after merges."""
    if "county" not in df.columns:
        if "county_x" in df.columns:
            df = df.rename(columns={"county_x": "county"})
        elif "NAME" in df.columns:
            df["county"] = df["NAME"]
    return df


def _with_branch_key(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a stable branch key exists for unique-branch metrics."""
    out = df.copy()
    if "branch_key" in out.columns:
        return out

    cert = out.get("cert", pd.Series(index=out.index, dtype=object)).astype(str).str.strip()
    office = pd.to_numeric(out.get("office_number", pd.Series(index=out.index, dtype=float)), errors="coerce")
    office_str = office.astype("Int64").astype(str)
    valid = office.notna() & cert.ne("") & cert.ne("nan")
    out["branch_key"] = np.where(valid, cert + "::" + office_str, np.nan)

    if out["branch_key"].isna().any():
        fallback = (
            out.get("institution_name", pd.Series(index=out.index, dtype=object)).astype(str).str.strip().str.upper()
            + "::"
            + out.get("branch_name", pd.Series(index=out.index, dtype=object)).astype(str).str.strip().str.upper()
            + "::"
            + out.get("address", pd.Series(index=out.index, dtype=object)).astype(str).str.strip().str.upper()
            + "::"
            + out.get("city", pd.Series(index=out.index, dtype=object)).astype(str).str.strip().str.upper()
        )
        out.loc[out["branch_key"].isna(), "branch_key"] = fallback[out["branch_key"].isna()]
    return out


target_loc_count = int(
    branches["institution_name"].str.contains(target_bank, case=False, na=False).sum()
) if "institution_name" in branches.columns else 0
target_sod_count = int(
    sod["institution_name"].str.contains(target_bank, case=False, na=False).sum()
) if "institution_name" in sod.columns else 0
if target_loc_count and target_sod_count and target_loc_count != target_sod_count:
    st.info(
        f"Data note: FDIC Locations shows **{target_loc_count}** branches for {target_bank}, "
        f"while FDIC SOD shows **{target_sod_count}** deposit-reporting branches for the current year. "
        "Deposit Analysis charts use the SOD branch universe."
    )


tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Maturity Curve", "Cohort Analysis", "Per Capita",
    "Regression Models", "Historical Panel",
])

# ── Tab 1: Maturity Curve ───────────────────────────────────────────────
with tab1:
    st.subheader("Branch Maturity: Deposits vs Age")
    render_analysis_help(
        "Maturity Curve",
        "Shows how deposit levels change with branch age and where growth typically slows.",
        how_to_read=[
            "Use scatter correlation for broad age/deposit relationship.",
            "Use bucketed curve to identify practical maturity milestones.",
        ],
        limits=[
            "Age effects can be confounded by geography, format, and historical acquisitions.",
        ],
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        scope = st.radio("Scope", ["All Banks", "Target Bank Only"], horizontal=True, key="mat_scope")
    with col2:
        log_scale = st.checkbox("Log-scale deposits", value=False)
    with col3:
        remove_outliers = st.checkbox("Remove outliers (5-95%)", value=True)

    mat_df = sod.copy()
    if scope == "Target Bank Only":
        mat_df = mat_df[mat_df["institution_name"].str.contains(target_bank, case=False, na=False)]

    mat_df = apply_maturity_filters(mat_df)
    mat_df = _ensure_age(mat_df)

    if "branch_age_years" in mat_df.columns and "deposits" in mat_df.columns:
        scatter_result = maturity_scatter(mat_df, log_deposits=log_scale, remove_outliers=remove_outliers)
        if not scatter_result["scatter_df"].empty:
            sdf = scatter_result["scatter_df"]
            y_col = scatter_result["y_col"]

            fig = px.scatter(
                sdf, x="branch_age_years", y=y_col,
                opacity=0.4, labels={"branch_age_years": "Branch Age (years)", y_col: y_col.replace("_", " ").title()},
                title=f"Deposits vs Branch Age (n={scatter_result['n_branches']:,})",
            )
            z = np.polyfit(sdf["branch_age_years"], sdf[y_col], 1)
            x_line = np.linspace(sdf["branch_age_years"].min(), sdf["branch_age_years"].max(), 100)
            fig.add_trace(go.Scatter(x=x_line, y=np.polyval(z, x_line), mode="lines", name="Linear Trend", line=dict(color="red", width=2)))
            st.plotly_chart(fig, use_container_width=True)

            c1, c2, c3 = st.columns(3)
            c1.metric("Correlation", f"{scatter_result['correlation']:.3f}")
            c2.metric("Avg Young (<10yr)", f"${scatter_result['avg_young']/1e6:.1f}M" if pd.notna(scatter_result['avg_young']) else "N/A")
            c3.metric("Avg Mature (>30yr)", f"${scatter_result['avg_mature']/1e6:.1f}M" if pd.notna(scatter_result['avg_mature']) else "N/A")

            # Maturity curve (bucketed)
            st.markdown("---")
            st.subheader("Age-Bucketed Maturity Curve")
            render_analysis_help(
                "Age-Bucketed Curve",
                "Aggregates branches into age buckets to reduce noise and show maturity pattern shape.",
                how_to_read=[
                    "Median is robust to outliers; mean highlights tail effects.",
                ],
                limits=[
                    "Bucket width changes the apparent smoothness of the curve.",
                ],
            )
            bucket_width = st.slider("Bucket width (years)", 3, 10, 5)
            curve_result = maturity_curve(mat_df, bucket_width=bucket_width)
            if not curve_result["curve_df"].empty:
                cdf = curve_result["curve_df"]
                cdf["median_M"] = cdf["median_deposits"] / 1e6
                cdf["mean_M"] = cdf["mean_deposits"] / 1e6
                fig2 = go.Figure()
                fig2.add_trace(go.Bar(x=cdf["age_bucket"], y=cdf["median_M"], name="Median Deposits ($M)"))
                fig2.add_trace(go.Scatter(x=cdf["age_bucket"], y=cdf["mean_M"], name="Mean Deposits ($M)", mode="lines+markers"))
                fig2.update_layout(xaxis_title="Age Bucket", yaxis_title="Deposits ($M)", barmode="overlay")
                st.plotly_chart(fig2, use_container_width=True)
                if curve_result["inflection_age"]:
                    st.info(f"Growth inflection detected at ~{curve_result['inflection_age']} years")
                export_button(cdf, "maturity_curve.csv")

            # Diagnostic: linear vs quadratic vs log
            st.markdown("---")
            st.subheader("Curve Fit Diagnostics")
            render_analysis_help(
                "Curve Fit Diagnostics",
                "Compares linear, quadratic, and log fits to age/deposit relationship.",
                how_to_read=[
                    "Higher R² indicates better descriptive fit for this sample.",
                ],
                limits=[
                    "Best fit here is descriptive and not a causal growth law.",
                ],
            )
            diag = age_deposits_diagnostic(mat_df)
            if "models" in diag:
                for model_name, info in diag["models"].items():
                    st.write(f"**{model_name.title()}**: R² = {info['r2']:.4f}")
                st.success(f"Best fit: **{diag['best_fit'].title()}**")
        else:
            st.info("Not enough data for maturity scatter after filtering.")
    else:
        st.info("SOD data missing `branch_age_years` or `deposits` columns.")


# ── Tab 2: Cohort Analysis ──────────────────────────────────────────────
with tab2:
    st.subheader("Branch Cohort Analysis")
    render_analysis_help(
        "Cohort Analysis",
        "Compares branch cohorts by opening period to show structural differences in scale and maturity.",
        how_to_read=[
            "Read branch count and average deposits together to separate scale from performance.",
        ],
        limits=[
            "Cohort composition may reflect acquisition waves and historical strategy shifts.",
        ],
    )

    # Use multi-year if available for richer cohort trends
    has_multi = not multi_year_sod.empty
    if has_multi:
        st.success(f"Using multi-year SOD data ({multi_year_sod['year'].nunique()} years: "
                   f"{int(multi_year_sod['year'].min())}–{int(multi_year_sod['year'].max())})")
    else:
        st.info("Using single-year SOD (2024). Check **Load historical SOD** and choose a year range in the sidebar, then re-load.")

    col1, col2, col3 = st.columns(3)
    with col1:
        period = st.radio("Period", ["decade", "5-year"], horizontal=True, key="cohort_period")
    with col2:
        min_cohort = st.slider("Min cohort size", 3, 20, 5, key="cohort_min")
    with col3:
        cohort_scope = st.radio("Scope", ["All Banks", "Target Bank Only"], horizontal=True, key="cohort_scope")

    # Pick the best available data source
    cohort_source = multi_year_sod if has_multi else sod
    cohort_df_input = _ensure_age(cohort_source.copy())

    if cohort_scope == "Target Bank Only":
        cohort_df_input = cohort_df_input[
            cohort_df_input["institution_name"].str.contains(target_bank, case=False, na=False)
        ]

    result = cohort_analysis(cohort_df_input, period=period, min_cohort_size=min_cohort)
    if not result["cohort_df"].empty:
        coh = result["cohort_df"]
        if has_multi:
            st.caption("Branch counts are unique branches (latest available year per branch), not branch-year observations.")

        # Dual-axis: branch count + avg deposits
        fig = go.Figure()
        fig.add_trace(go.Bar(x=coh["cohort_label"], y=coh["n_branches"], name="Unique Branches", yaxis="y"))
        fig.add_trace(go.Scatter(
            x=coh["cohort_label"], y=coh["avg_deposits"] / 1e6,
            name="Avg Deposits ($M)", yaxis="y2", mode="lines+markers",
        ))
        fig.update_layout(
            yaxis=dict(title="Number of Unique Branches"),
            yaxis2=dict(title="Avg Deposits ($M)", overlaying="y", side="right"),
            xaxis_title="Cohort",
            title="Branch Count & Average Deposits by Cohort",
            margin=dict(l=40, r=90, t=70, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Box plot: deposit distribution by cohort
        if "detail_df" in result and not result["detail_df"].empty:
            detail = result["detail_df"]
            detail["deposits_M"] = detail["deposits"] / 1e6
            fig_box = px.box(
                detail, x="cohort_label", y="deposits_M",
                title="Deposit Distribution by Cohort",
                labels={"cohort_label": "Cohort", "deposits_M": "Deposits ($M)"},
            )
            st.plotly_chart(fig_box, use_container_width=True)

        # Multi-year cohort trends (only if multi-year data available)
        if has_multi and "detail_df" in result:
            st.markdown("---")
            st.subheader("Cohort Deposit Growth Over Time")
            render_analysis_help(
                "Cohort Trend Over Time",
                "Tracks cohort deposit progression year by year when multi-year SOD is available.",
                how_to_read=[
                    "Slope differences highlight which cohorts are compounding faster.",
                ],
                limits=[
                    "Survivorship and reporting changes can affect trend comparability.",
                ],
            )
            detail = result.get("detail_ts_df", result["detail_df"])
            if "year" in detail.columns:
                detail = _with_branch_key(detail)
                cohort_year = detail.groupby(["cohort_label", "year"]).agg(
                    avg_deposits=("deposits", "mean"),
                    n_branches=("branch_key", "nunique"),
                ).reset_index()
                cohort_year["avg_deposits_M"] = cohort_year["avg_deposits"] / 1e6
                # Only show cohorts with data in multiple years
                multi_yr_cohorts = cohort_year.groupby("cohort_label")["year"].nunique()
                multi_yr_cohorts = multi_yr_cohorts[multi_yr_cohorts > 1].index
                cohort_year = cohort_year[cohort_year["cohort_label"].isin(multi_yr_cohorts)]
                if not cohort_year.empty:
                    fig_trend = px.line(
                        cohort_year, x="year", y="avg_deposits_M", color="cohort_label",
                        title="Average Deposits by Cohort Over Time",
                        labels={"avg_deposits_M": "Avg Deposits ($M)", "year": "Year", "cohort_label": "Cohort"},
                        markers=True,
                    )
                    st.plotly_chart(fig_trend, use_container_width=True)

        # Maturity-adjusted performance
        st.markdown("---")
        st.subheader("Maturity-Adjusted Performance")
        render_analysis_help(
            "Maturity-Adjusted Performance",
            "Normalizes cohort deposit levels by average age to compare productivity by vintage.",
            how_to_read=[
                "Higher deposits per year-of-age can indicate stronger ramp efficiency.",
            ],
            limits=[
                "Age-normalization is simplistic and does not adjust for market mix.",
            ],
        )
        perf = coh[["cohort_label", "n_branches", "avg_deposits", "avg_age", "deposits_per_year_of_age"]].copy()
        perf["avg_deposits"] = perf["avg_deposits"].apply(lambda x: f"${x/1e6:.1f}M")
        perf["median_dpy"] = coh["deposits_per_year_of_age"].apply(lambda x: f"${x/1e6:.2f}M/yr")
        perf["avg_age"] = perf["avg_age"].apply(lambda x: f"{x:.0f} yr")
        perf["deposits_per_year_of_age"] = perf["deposits_per_year_of_age"].apply(lambda x: f"${x/1e6:.2f}M")
        perf.columns = ["Cohort", "Branches", "Avg Deposits", "Avg Age", "Deposits/Year of Age", "Perf"]
        perf = perf.drop(columns=["Perf"])
        st.dataframe(perf, hide_index=True, use_container_width=True)
        export_button(coh, "cohort_analysis.csv")

        # Cohort membership transparency
        st.markdown("---")
        st.subheader("Cohort Branch Membership")
        render_analysis_help(
            "Cohort Branch Membership",
            "Lists the exact branches included in the selected cohort bar.",
            how_to_read=[
                "Rows represent unique branches (latest available record per branch).",
                "Use this table to validate chart branch counts cohort by cohort.",
            ],
        )
        detail_latest = result.get("detail_df", pd.DataFrame()).copy()
        if not detail_latest.empty:
            cohort_options = coh["cohort_label"].astype(str).tolist()
            selected_cohort = st.selectbox("Cohort to inspect", cohort_options, key="cohort_membership_select")
            members = detail_latest[detail_latest["cohort_label"].astype(str) == str(selected_cohort)].copy()
            mcols = [c for c in ["branch_name", "institution_name", "city", "county", "year_opened", "year", "deposits"] if c in members.columns]
            members = members[mcols].sort_values(["year_opened", "branch_name"] if "year_opened" in members.columns else ["branch_name"])
            if "deposits" in members.columns:
                members["deposits"] = members["deposits"].apply(lambda x: f"${x/1e6:.1f}M" if pd.notna(x) else "N/A")
            st.caption(f"{len(members):,} unique branches in cohort {selected_cohort}.")
            st.dataframe(members, hide_index=True, use_container_width=True)
        else:
            st.info("No cohort membership detail available.")

        # Acquisition detection
        st.markdown("---")
        st.subheader("Potential Acquisitions (Bulk Openings)")
        render_analysis_help(
            "Potential Acquisition Detection",
            "Flags concentrated opening patterns by institution/date that may represent acquisition events.",
            how_to_read=[
                "Large same-date clusters are worth validating against known M&A events.",
            ],
            limits=[
                "This is heuristic and can include false positives for organic rollout programs.",
            ],
        )
        acq = detect_acquisitions(cohort_source, threshold=3)
        if not acq.empty:
            st.dataframe(acq.head(20), hide_index=True, use_container_width=True)
        else:
            st.info("No bulk opening patterns detected.")
    else:
        st.info("Not enough data for cohort analysis.")


# ── Tab 3: Per Capita ───────────────────────────────────────────────────
with tab3:
    st.subheader("Per-Capita Banking Metrics by County")
    render_analysis_help(
        "Per-Capita County Metrics",
        "Benchmarks county banking depth using population-normalized metrics.",
        how_to_read=[
            "Use deposits-per-capita and people-per-branch jointly to identify underserved demand.",
        ],
        limits=[
            "Population-normalized metrics can mask intra-county concentration.",
        ],
    )

    if demographics.empty:
        st.warning("Demographics data unavailable for this state selection. Reload data to retry Census enrichment.")
    else:
        pc = per_capita_analysis(sod, demographics)
        pc = _county_col(pc)
        if not pc.empty:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Counties", len(pc))
            c2.metric("Avg Deposits/Capita", f"${pc['deposits_per_capita'].mean():,.0f}")
            c3.metric("Avg Branches/10K", f"{pc['branches_per_10K'].mean():.1f}")
            c4.metric("Avg People/Branch", f"{pc['people_per_branch'].mean():,.0f}")

            # Scatter: deposits per capita vs income
            hover_col = "county" if "county" in pc.columns else ("NAME" if "NAME" in pc.columns else None)
            if "median_income" in pc.columns:
                scatter_kwargs = dict(x="median_income", y="deposits_per_capita", size="population",
                                     labels={"median_income": "Median Income ($)", "deposits_per_capita": "Deposits/Capita ($)"},
                                     title="Deposits per Capita vs Income")
                if hover_col:
                    scatter_kwargs["hover_name"] = hover_col
                fig = px.scatter(pc, **scatter_kwargs)
                st.plotly_chart(fig, use_container_width=True)

            # Bar: branches per 10K
            x_col = hover_col or pc.index.astype(str)
            top_pc = pc.nlargest(20, "branches_per_10K")
            fig2 = px.bar(
                top_pc, x=hover_col if hover_col else top_pc.index.astype(str), y="branches_per_10K",
                title="Top 20 Counties: Branches per 10K Population",
            )
            fig2.update_xaxes(tickangle=-45)
            st.plotly_chart(fig2, use_container_width=True)

            # Underserved
            st.subheader("Most Underserved Counties")
            under_cols = [c for c in ["county", "NAME", "population", "branch_count", "people_per_branch", "deposits_per_capita"] if c in pc.columns]
            underserved = pc.nlargest(10, "people_per_branch")[under_cols].copy()
            if "population" in underserved.columns:
                underserved["population"] = underserved["population"].apply(lambda x: f"{x/1000:.0f}K")
            if "people_per_branch" in underserved.columns:
                underserved["people_per_branch"] = underserved["people_per_branch"].apply(lambda x: f"{x:,.0f}")
            if "deposits_per_capita" in underserved.columns:
                underserved["deposits_per_capita"] = underserved["deposits_per_capita"].apply(lambda x: f"${x:,.0f}")
            st.dataframe(underserved, hide_index=True, use_container_width=True)

            export_button(pc, "per_capita_metrics.csv")
        else:
            st.info("Could not compute per-capita metrics. Check data alignment.")


# ── Tab 4: Regression Models ────────────────────────────────────────────
with tab4:
    st.subheader("Deposit Regression Models")
    render_analysis_help(
        "Regression Models",
        "Estimates how deposits relate to market drivers at county or branch level.",
        how_to_read=[
            "County-level coefficients provide directional sensitivity.",
            "Branch-level feature importances rank predictive signal contribution.",
        ],
        limits=[
            "These models are associational and should not be interpreted as causal effects.",
        ],
    )

    model_level = st.radio("Level", ["County-level", "Branch-level"], horizontal=True, key="reg_level")

    if model_level == "County-level":
        if demographics.empty:
            st.warning("Demographics data unavailable for county regression. Reload data to retry Census enrichment.")
        else:
            model_type = st.selectbox("Model type", ["log_ols", "ols", "poisson"], key="county_model")
            y_var = st.selectbox("Dependent variable", ["total_deposits", "branch_count", "num_banks"], key="county_y")

            pc = per_capita_analysis(sod, demographics)
            if not pc.empty:
                with st.spinner("Fitting county regression..."):
                    result = run_county_regression(pc, demographics, y_var=y_var, model_type=model_type)

                if "error" in result:
                    st.warning(result["error"])
                else:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("R²", f"{result['r_squared']:.4f}")
                    c2.metric("Adj R²", f"{result['adj_r_squared']:.4f}")
                    c3.metric("Observations", result["n_obs"])

                    st.subheader("Coefficients")
                    coef_df = pd.DataFrame({
                        "Feature": list(result["coefficients"].keys()),
                        "Coefficient": list(result["coefficients"].values()),
                        "P-value": [result["pvalues"].get(k, np.nan) for k in result["coefficients"]],
                    })
                    coef_df["Significant"] = coef_df["P-value"].apply(lambda p: "Yes" if p < 0.05 else "No")
                    st.dataframe(coef_df, hide_index=True, use_container_width=True)

                    pred_df = result["predictions_df"]
                    fig = px.scatter(
                        pred_df, x="predicted", y=y_var,
                        title="Actual vs Predicted",
                        labels={"predicted": "Predicted", y_var: "Actual"},
                    )
                    fig.add_trace(go.Scatter(
                        x=[pred_df["predicted"].min(), pred_df["predicted"].max()],
                        y=[pred_df["predicted"].min(), pred_df["predicted"].max()],
                        mode="lines", name="Perfect Fit", line=dict(dash="dash", color="red"),
                    ))
                    st.plotly_chart(fig, use_container_width=True)

                    if "performance_pct" in pred_df.columns and "county" in pred_df.columns:
                        st.subheader("County Performance vs Expectation")
                        top = pred_df.nlargest(10, "performance_pct")[["county", y_var, "predicted", "performance_pct"]]
                        bottom = pred_df.nsmallest(10, "performance_pct")[["county", y_var, "predicted", "performance_pct"]]
                        c1, c2 = st.columns(2)
                        with c1:
                            st.write("**Outperformers**")
                            st.dataframe(top, hide_index=True)
                        with c2:
                            st.write("**Underperformers**")
                            st.dataframe(bottom, hide_index=True)
            else:
                st.info("Could not compute per-capita data for regression.")

    else:  # Branch-level
        model_type = st.selectbox("Algorithm", ["gbm", "rf"], format_func=lambda x: "Gradient Boosting" if x == "gbm" else "Random Forest", key="branch_model")

        branch_df = _ensure_age(sod.copy())

        with st.spinner("Fitting branch-level model..."):
            result = run_branch_regression(branch_df, model_type=model_type)

        if "error" in result:
            st.warning(result["error"])
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Training R²", f"{result['r2']:.4f}")
            c2.metric("CV R² (mean)", f"{result['cv_r2_mean']:.4f}")
            c3.metric("Features Used", len(result["features"]))

            st.subheader("Feature Importances")
            imp = result["feature_importances"]
            imp_df = pd.DataFrame({"Feature": list(imp.keys()), "Importance": list(imp.values())}).sort_values("Importance", ascending=True)
            fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h", title="Feature Importances")
            st.plotly_chart(fig, use_container_width=True)


# ── Tab 5: Historical Panel ─────────────────────────────────────────────
with tab5:
    st.subheader("Multi-Year Historical Panel")
    render_analysis_help(
        "Historical Panel",
        "Tracks branch and deposit evolution across years for trend and stability analysis.",
        how_to_read=[
            "Compare total and median trends to detect growth concentration.",
            "Use first-vs-last growth to find consistent growers and decliners.",
        ],
        limits=[
            "Panel continuity depends on branch identifier consistency across years.",
        ],
    )

    if multi_year_sod.empty:
        st.warning("Historical SOD data not loaded. Check **Load historical SOD** and choose a year range in the sidebar, then click **Load Data** again.")

        # On-page fallback button
        if st.button("Load Historical SOD Now", key="load_hist_btn"):
            hist_start = int(cfg.get("hist_start_year", 2020))
            hist_end = int(cfg.get("hist_end_year", 2024))
            with st.spinner(f"Loading multi-year SOD ({hist_start}-{hist_end})... this may take a minute."):
                multi_year_sod = load_multi_year_sod(cfg["state"], start_year=hist_start, end_year=hist_end)
                data["multi_year_sod"] = multi_year_sod
                st.session_state["hub_data"] = data
            st.rerun()
    else:
        panel = create_panel_dataset(multi_year_sod, demographics)
        if not panel.empty and "year" in panel.columns:
            panel = _with_branch_key(panel)
            years = sorted(panel["year"].dropna().unique())
            st.success(f"Panel spans {len(years)} years: {int(min(years))}–{int(max(years))} | "
                       f"{len(panel):,} branch-year observations")

            # Scope filter
            hist_scope = st.radio("Scope", ["All Banks", "Target Bank Only"], horizontal=True, key="hist_scope")
            if hist_scope == "Target Bank Only":
                panel = panel[panel["institution_name"].str.contains(target_bank, case=False, na=False)]

            # Aggregate by year
            yearly = panel.groupby("year").agg(
                total_deposits=("deposits", "sum"),
                avg_deposits=("deposits", "mean"),
                median_deposits=("deposits", "median"),
                n_branches=("branch_key", "nunique"),
                n_banks=("institution_name", "nunique"),
            ).reset_index()

            if len(yearly) > 1:
                fig = go.Figure()
                fig.add_trace(go.Bar(x=yearly["year"], y=yearly["n_branches"], name="Unique Branches", yaxis="y", opacity=0.6))
                fig.add_trace(go.Scatter(
                    x=yearly["year"], y=yearly["total_deposits"] / 1e9,
                    name="Total Deposits ($B)", yaxis="y2", mode="lines+markers",
                ))
                fig.update_layout(
                    yaxis=dict(title="Unique Branches"),
                    yaxis2=dict(title="Total Deposits ($B)", overlaying="y", side="right"),
                    xaxis_title="Year",
                    title="Branch Count & Total Deposits Over Time",
                    margin=dict(l=40, r=90, t=70, b=40),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Average deposits trend
                fig_avg = go.Figure()
                fig_avg.add_trace(go.Scatter(x=yearly["year"], y=yearly["avg_deposits"] / 1e6, mode="lines+markers", name="Mean"))
                fig_avg.add_trace(go.Scatter(x=yearly["year"], y=yearly["median_deposits"] / 1e6, mode="lines+markers", name="Median"))
                fig_avg.update_layout(xaxis_title="Year", yaxis_title="Deposits ($M)", title="Average vs Median Deposits Per Branch")
                st.plotly_chart(fig_avg, use_container_width=True)

            # Year-over-year summary table
            st.subheader("Year-over-Year Summary")
            render_analysis_help(
                "Year-over-Year Summary",
                "Summarizes deposit and branch count progression by year.",
                how_to_read=[
                    "Read branch counts with deposit totals to distinguish unit growth from productivity growth.",
                ],
            )
            ytable = yearly.copy()
            ytable["year"] = ytable["year"].astype(int)
            ytable["total_deposits"] = ytable["total_deposits"].apply(lambda x: f"${x/1e9:.2f}B")
            ytable["avg_deposits"] = ytable["avg_deposits"].apply(lambda x: f"${x/1e6:.1f}M")
            ytable["median_deposits"] = ytable["median_deposits"].apply(lambda x: f"${x/1e6:.1f}M")
            ytable.columns = ["Year", "Total Deposits", "Avg Deposits", "Median Deposits", "Branches", "Banks"]
            st.dataframe(ytable, hide_index=True, use_container_width=True)

            # Cohort decade trends over years
            if "cohort_decade" in panel.columns:
                st.markdown("---")
                st.subheader("Deposit Growth by Cohort Over Time")
                render_analysis_help(
                    "Cohort Growth Through Time",
                    "Shows whether older or newer branch vintages are leading growth across years.",
                    how_to_read=[
                        "Divergence between cohort lines can indicate strategic-era differences.",
                    ],
                )
                cohort_year = panel.groupby(["cohort_decade", "year"]).agg(
                    avg_deposits=("deposits", "mean"),
                    n_branches=("branch_key", "nunique"),
                ).reset_index()
                cohort_year = cohort_year.dropna(subset=["cohort_decade"])
                cohort_year["cohort_decade"] = cohort_year["cohort_decade"].astype(str)
                cohort_year["avg_deposits_M"] = cohort_year["avg_deposits"] / 1e6
                # Only show cohorts with enough data
                decent = cohort_year.groupby("cohort_decade")["n_branches"].sum()
                decent = decent[decent >= 10].index
                cohort_year = cohort_year[cohort_year["cohort_decade"].isin(decent)]
                if not cohort_year.empty:
                    fig2 = px.line(
                        cohort_year, x="year", y="avg_deposits_M", color="cohort_decade",
                        title="Average Deposits by Cohort Decade Over Time",
                        labels={"avg_deposits_M": "Avg Deposits ($M)", "year": "Year", "cohort_decade": "Cohort"},
                        markers=True,
                    )
                    st.plotly_chart(fig2, use_container_width=True)

            # Branch-level deposit changes
            if len(years) >= 2:
                st.markdown("---")
                st.subheader("Deposit Growth: First vs Last Year")
                render_analysis_help(
                    "First vs Last Year Growth",
                    "Compares matched branches between panel endpoints to identify persistent winners/losers.",
                    how_to_read=[
                        "Pair growth percent with absolute change to avoid small-base distortions.",
                    ],
                )
                first_yr, last_yr = int(min(years)), int(max(years))
                first = panel[panel["year"] == first_yr].set_index("branch_key")[["deposits", "institution_name", "branch_name", "county"]].rename(columns={"deposits": "deposits_first"})
                last = panel[panel["year"] == last_yr].set_index("branch_key")[["deposits"]].rename(columns={"deposits": "deposits_last"})
                matched = first.join(last, how="inner").dropna()
                if not matched.empty:
                    matched["growth_pct"] = ((matched["deposits_last"] - matched["deposits_first"]) / matched["deposits_first"].clip(lower=1) * 100).round(1)
                    matched["abs_change_M"] = ((matched["deposits_last"] - matched["deposits_first"]) / 1e6).round(1)

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Matched Branches", f"{len(matched):,}")
                    c2.metric("Median Growth", f"{matched['growth_pct'].median():.1f}%")
                    c3.metric("Avg Abs Change", f"${matched['abs_change_M'].mean():.1f}M")

                    # Top growers and decliners
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Top Growers ({first_yr}-{last_yr})**")
                        growers = matched.nlargest(10, "growth_pct")[["branch_name", "institution_name", "county", "growth_pct", "abs_change_M"]].copy()
                        growers.columns = ["Branch", "Bank", "County", "Growth %", "Change ($M)"]
                        st.dataframe(growers, hide_index=True)
                    with col2:
                        st.write(f"**Top Decliners ({first_yr}-{last_yr})**")
                        decliners = matched.nsmallest(10, "growth_pct")[["branch_name", "institution_name", "county", "growth_pct", "abs_change_M"]].copy()
                        decliners.columns = ["Branch", "Bank", "County", "Growth %", "Change ($M)"]
                        st.dataframe(decliners, hide_index=True)

                    # Growth distribution
                    fig_hist = px.histogram(matched, x="growth_pct", nbins=50, title="Distribution of Branch Deposit Growth %")
                    fig_hist.add_vline(x=0, line_dash="dash", line_color="red")
                    st.plotly_chart(fig_hist, use_container_width=True)

            export_button(panel, "historical_panel.csv")
        else:
            st.info("Panel dataset empty or missing year column.")
