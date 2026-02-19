"""Deposit analysis: maturity curves, cohort analysis, per-capita, regression models."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _with_branch_key(df: pd.DataFrame) -> pd.DataFrame:
    """Create a stable branch key for unique-branch counting across panel rows."""
    out = df.copy()
    if "branch_key" in out.columns:
        return out

    cert = out.get("cert", pd.Series(index=out.index, dtype=object)).astype(str).str.strip()
    office = pd.to_numeric(out.get("office_number", pd.Series(index=out.index, dtype=float)), errors="coerce")
    office_str = office.astype("Int64").astype(str)
    valid = office.notna() & cert.ne("") & cert.ne("nan")

    out["branch_key"] = np.where(valid, cert + "::" + office_str, np.nan)

    # Fallback key when cert/office_number is unavailable.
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


def apply_maturity_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply maturity-specific filters beyond base SOD filters.

    - Exclude in-store branches (keep only service_type == 11)
    - Exclude branches <=1 year old with deposits >= $25M (anomalous first-year)
    """
    out = df.copy()
    if "service_type" in out.columns:
        out = out[out["service_type"] == 11]
    age = out.get("branch_age_years", pd.Series(dtype=float))
    deps = out.get("deposits", pd.Series(dtype=float))
    mask = ~((age.fillna(999) <= 1) & (deps.fillna(0) >= 25_000_000))
    return out[mask]


def maturity_scatter(
    df: pd.DataFrame,
    log_deposits: bool = False,
    remove_outliers: bool = True,
    percentile_lo: float = 5.0,
    percentile_hi: float = 95.0,
    max_age: int = 100,
) -> dict:
    """Deposits vs branch age scatter with OLS statistics.

    Returns dict with scatter_df, correlation, avg_young, avg_mature, n_branches.
    """
    data = df.dropna(subset=["deposits", "branch_age_years"]).copy()
    data = data[(data["deposits"] > 0) & (data["branch_age_years"] > 0)]
    data = data[data["branch_age_years"] <= max_age]

    if remove_outliers and len(data) > 20:
        lo = data["deposits"].quantile(percentile_lo / 100)
        hi = data["deposits"].quantile(percentile_hi / 100)
        data = data[(data["deposits"] >= lo) & (data["deposits"] <= hi)]

    if data.empty:
        return {"scatter_df": pd.DataFrame(), "correlation": np.nan}

    y_col = "log_deposits" if log_deposits else "deposits_millions"
    if log_deposits:
        data["log_deposits"] = np.log10(data["deposits"] + 1)
    else:
        data["deposits_millions"] = data["deposits"] / 1e6

    corr = data["branch_age_years"].corr(data[y_col])
    young = data[data["branch_age_years"] <= 10]["deposits"].mean()
    mature = data[data["branch_age_years"] > 30]["deposits"].mean()

    return {
        "scatter_df": data,
        "y_col": y_col,
        "correlation": corr,
        "avg_young": young,
        "avg_mature": mature,
        "n_branches": len(data),
    }


def maturity_curve(
    df: pd.DataFrame,
    bucket_width: int = 5,
    min_obs: int = 5,
) -> dict:
    """Age-bucketed maturity curve.

    Returns dict with curve_df and inflection_age.
    """
    data = df.dropna(subset=["deposits", "branch_age_years"]).copy()
    data = data[(data["deposits"] > 0) & (data["branch_age_years"] > 0)]

    if data.empty:
        return {"curve_df": pd.DataFrame(), "inflection_age": None}

    data["age_bucket"] = (data["branch_age_years"] // bucket_width) * bucket_width
    curve = data.groupby("age_bucket").agg(
        median_deposits=("deposits", "median"),
        mean_deposits=("deposits", "mean"),
        std_deposits=("deposits", "std"),
        count=("deposits", "count"),
    ).reset_index()
    curve = curve[curve["count"] >= min_obs]

    # Inflection: where growth rate first drops below 5% of max rate
    if len(curve) >= 3:
        growth = curve["median_deposits"].diff()
        max_growth = growth.max()
        if max_growth > 0:
            slow = curve[growth < max_growth * 0.05]
            inflection = int(slow["age_bucket"].iloc[0]) if not slow.empty else None
        else:
            inflection = None
    else:
        inflection = None

    return {"curve_df": curve, "inflection_age": inflection}


def cohort_analysis(
    df: pd.DataFrame,
    period: str = "decade",
    min_cohort_size: int = 5,
) -> dict:
    """Group branches by opening period with maturity-adjusted metrics."""
    data = df.dropna(subset=["deposits", "year_opened", "branch_age_years"]).copy()
    data = data[(data["deposits"] > 0) & (data["year_opened"] > 1900)]
    data = _with_branch_key(data)

    if data.empty:
        return {"cohort_df": pd.DataFrame()}

    has_year = "year" in data.columns and data["year"].notna().any()
    snapshot_year = None
    if has_year:
        # Summary cohorts should represent the latest loaded-year snapshot.
        y = pd.to_numeric(data["year"], errors="coerce")
        if y.notna().any():
            snapshot_year = int(y.max())
            latest = data[y == snapshot_year].copy()
        else:
            latest = data.copy()
        # De-duplicate just in case the same branch appears more than once in that year.
        latest = latest.sort_values("deposits").drop_duplicates(subset=["branch_key"], keep="last")
    else:
        latest = data.copy()

    if period == "decade":
        latest["cohort_label"] = (latest["year_opened"] // 10 * 10).astype(int).astype(str) + "s"
        latest["cohort_sort"] = latest["year_opened"] // 10 * 10
        data["cohort_label"] = (data["year_opened"] // 10 * 10).astype(int).astype(str) + "s"
    else:
        latest["cohort_label"] = (latest["year_opened"] // 5 * 5).astype(int).astype(str)
        latest["cohort_sort"] = latest["year_opened"] // 5 * 5
        data["cohort_label"] = (data["year_opened"] // 5 * 5).astype(int).astype(str)

    cohorts = latest.groupby(["cohort_label", "cohort_sort"]).agg(
        n_branches=("branch_key", "nunique"),
        total_deposits=("deposits", "sum"),
        avg_deposits=("deposits", "mean"),
        median_deposits=("deposits", "median"),
        avg_age=("branch_age_years", "mean"),
    ).reset_index().sort_values("cohort_sort")

    cohorts = cohorts[cohorts["n_branches"] >= min_cohort_size]
    cohorts["deposits_per_year_of_age"] = (
        cohorts["avg_deposits"] / cohorts["avg_age"].clip(lower=1)
    )

    return {
        "cohort_df": cohorts,
        "detail_df": latest,
        "detail_ts_df": data,
        "snapshot_year": snapshot_year,
    }


def detect_acquisitions(
    df: pd.DataFrame,
    threshold: int = 3,
) -> pd.DataFrame:
    """Detect bulk openings (same bank, same date) signaling acquisitions."""
    data = df.dropna(subset=["year_opened"]).copy()
    if "established_date" in data.columns:
        grouped = data.groupby(
            ["institution_name", "established_date"]
        ).size().reset_index(name="n_branches")
    else:
        grouped = data.groupby(
            ["institution_name", "year_opened"]
        ).size().reset_index(name="n_branches")

    bulk = grouped[grouped["n_branches"] >= threshold].sort_values(
        "n_branches", ascending=False
    )
    return bulk


def per_capita_analysis(
    sod_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
) -> pd.DataFrame:
    """County-level per-capita metrics (wrapper for feature_builder version)."""
    from branch_hub.features.feature_builder import compute_per_capita_metrics
    return compute_per_capita_metrics(sod_df, demographics_df)


def run_county_regression(
    per_capita_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    y_var: str = "total_deposits",
    model_type: str = "log_ols",
) -> dict:
    """County-level regression: OLS, Log-OLS, or Poisson GLM."""
    import statsmodels.api as sm
    from sklearn.preprocessing import StandardScaler

    x_candidates = [
        "population", "median_income", "num_banks",
        "median_home_value", "pct_high_income",
    ]
    # Merge demographics into per_capita if not already present
    if "median_income" not in per_capita_df.columns and not demographics_df.empty:
        from branch_hub.features.feature_builder import clean_county_name
        demo = demographics_df.copy()
        demo["county_clean"] = demo["NAME"].apply(clean_county_name)
        df = per_capita_df.merge(demo, on="county_clean", how="left", suffixes=("", "_demo"))
    else:
        df = per_capita_df.copy()

    available = [c for c in x_candidates if c in df.columns]
    cols = available + [y_var]
    clean = df[cols].dropna()
    clean = clean[clean[y_var] > 0]

    if len(clean) < 10:
        return {"error": f"Only {len(clean)} observations (need 10+)"}

    X_raw = clean[available].values
    Y = clean[y_var].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    X_const = sm.add_constant(X_scaled)

    if model_type == "log_ols":
        Y_model = np.log(Y)
        model = sm.OLS(Y_model, X_const).fit()
        predictions = np.exp(model.predict(X_const))
    elif model_type == "poisson":
        Y_scaled = Y / Y.mean()
        model = sm.GLM(Y_scaled, X_const, family=sm.families.Poisson()).fit()
        predictions = model.predict(X_const) * Y.mean()
    else:  # ols
        model = sm.OLS(Y, X_const).fit()
        predictions = model.predict(X_const)

    clean = clean.copy()
    clean["predicted"] = predictions
    clean["residual"] = Y - predictions
    clean["performance_pct"] = ((Y - predictions) / predictions.clip(min=1) * 100).round(1)

    coefficients = dict(zip(["const"] + available, model.params))
    pvalues = dict(zip(["const"] + available, model.pvalues))

    return {
        "r_squared": model.rsquared if hasattr(model, "rsquared") else np.nan,
        "adj_r_squared": getattr(model, "rsquared_adj", np.nan),
        "coefficients": coefficients,
        "pvalues": pvalues,
        "n_obs": len(clean),
        "predictions_df": clean,
        "model_type": model_type,
        "features": available,
    }


def run_branch_regression(
    df: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
    model_type: str = "gbm",
) -> dict:
    """Branch-level regression using Random Forest or GBM."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.model_selection import cross_val_score

    if feature_cols is None:
        feature_cols = [
            "ta_population", "ta_median_income", "ta_competitor_count",
            "ta_total_branches", "ta_hhi", "ta_dist_weighted_intensity",
            "branch_age_years",
        ]

    available = [c for c in feature_cols if c in df.columns]
    target = "deposits"
    cols = available + [target]
    clean = df[cols].dropna()
    clean = clean[clean[target] > 0]

    if len(clean) < 30:
        return {"error": f"Only {len(clean)} observations (need 30+)"}

    X = clean[available].values
    y = np.log1p(clean[target].values)

    if model_type == "rf":
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    else:
        model = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)

    model.fit(X, y)
    r2 = model.score(X, y)
    cv_scores = cross_val_score(model, X, y, cv=min(5, len(clean)), scoring="r2")

    predictions = np.expm1(model.predict(X))
    actuals = clean[target].values

    clean = clean.copy()
    clean["predicted"] = predictions
    clean["performance_pct"] = ((actuals - predictions) / predictions.clip(min=1) * 100).round(1)

    importances = dict(zip(available, model.feature_importances_))

    return {
        "r2": r2,
        "cv_r2_mean": float(cv_scores.mean()),
        "feature_importances": importances,
        "predictions_df": clean,
        "features": available,
    }


def age_deposits_diagnostic(df: pd.DataFrame) -> dict:
    """Fit linear, quadratic, and log curves to age vs deposits."""
    data = df.dropna(subset=["deposits", "branch_age_years"]).copy()
    data = data[(data["deposits"] > 0) & (data["branch_age_years"] > 0)]

    # Remove outliers
    if len(data) > 20:
        lo = data["deposits"].quantile(0.05)
        hi = data["deposits"].quantile(0.95)
        data = data[(data["deposits"] >= lo) & (data["deposits"] <= hi)]

    data = data[data["branch_age_years"] <= 100]
    if len(data) > 2000:
        data = data.sample(2000, random_state=42)

    if len(data) < 10:
        return {"error": "Insufficient data"}

    x = data["branch_age_years"].values
    y = data["deposits"].values / 1e6  # in millions

    results = {}

    # Linear
    coeffs_lin = np.polyfit(x, y, 1)
    y_lin = np.polyval(coeffs_lin, x)
    ss_res = np.sum((y - y_lin) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    results["linear"] = {"r2": 1 - ss_res / ss_tot if ss_tot > 0 else 0, "coeffs": coeffs_lin.tolist()}

    # Quadratic
    coeffs_quad = np.polyfit(x, y, 2)
    y_quad = np.polyval(coeffs_quad, x)
    ss_res = np.sum((y - y_quad) ** 2)
    results["quadratic"] = {"r2": 1 - ss_res / ss_tot if ss_tot > 0 else 0, "coeffs": coeffs_quad.tolist()}

    # Logarithmic
    log_x = np.log(x + 1)
    coeffs_log = np.polyfit(log_x, y, 1)
    y_log = np.polyval(coeffs_log, log_x)
    ss_res = np.sum((y - y_log) ** 2)
    results["logarithmic"] = {"r2": 1 - ss_res / ss_tot if ss_tot > 0 else 0, "coeffs": coeffs_log.tolist()}

    best = max(results, key=lambda k: results[k]["r2"])
    return {"models": results, "best_fit": best, "scatter_df": data, "x": x, "y_millions": y}


def create_panel_dataset(
    multi_year_sod: pd.DataFrame,
    demographics_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Create branch-year panel from multi-year SOD data."""
    if multi_year_sod.empty:
        return pd.DataFrame()

    df = multi_year_sod.copy()
    df["year"] = pd.to_numeric(df.get("year", pd.Series(dtype=float)), errors="coerce")
    df["year_opened"] = pd.to_numeric(df.get("year_opened", pd.Series(dtype=float)), errors="coerce")
    df["branch_age_in_year"] = df["year"] - df["year_opened"]
    df["log_deposits"] = np.log1p(df["deposits"].fillna(0).clip(lower=0))
    df = _with_branch_key(df)

    # Cohort decade
    df["cohort_decade"] = (df["year_opened"] // 10 * 10).astype("Int64")

    if demographics_df is not None and not demographics_df.empty:
        from branch_hub.features.feature_builder import clean_county_name
        demo = demographics_df.copy()
        demo["county_clean"] = demo["NAME"].apply(clean_county_name)
        df["county_clean"] = df["county"].str.strip().str.upper()
        df = df.merge(
            demo[["county_clean", "population", "median_income", "median_home_value"]],
            on="county_clean", how="left", suffixes=("", "_demo"),
        )

    return df
