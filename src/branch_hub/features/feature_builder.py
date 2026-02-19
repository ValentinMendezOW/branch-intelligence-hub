"""Feature engineering for all models: builds the unified feature matrix."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from branch_hub.geo.distance import haversine_vectorized
from branch_hub.geo.trade_area import build_trade_area_features

logger = logging.getLogger(__name__)


def calculate_hhi(deposits_series: pd.Series) -> float:
    """Herfindahl-Hirschman Index on a 0-10 000 scale."""
    total = deposits_series.sum()
    if total == 0:
        return 0.0
    shares = deposits_series / total * 100
    return float((shares ** 2).sum())


def build_branch_features(
    branches_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    target_bank: Optional[str] = None,
    trade_area_radius: float = 3.0,
    all_branches_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build feature matrix for existing branches (used by brownfield & performance models).

    Adds trade-area, competition, and demographic features to each branch.

    Args:
        branches_df: Branches to compute features for (iterated).
        demographics_df: Demographics for trade-area enrichment.
        target_bank: Name of target bank for own/competitor split.
        trade_area_radius: Radius in miles for trade area.
        all_branches_df: Full branch universe for competitor counting.
            Falls back to branches_df if not provided.
    """
    ref_branches = all_branches_df if all_branches_df is not None else branches_df
    valid = branches_df.dropna(subset=["latitude", "longitude"]).copy()
    if valid.empty:
        return valid

    features_list = []
    for _, row in valid.iterrows():
        ta = build_trade_area_features(
            row["latitude"], row["longitude"],
            ref_branches, demographics_df,
            radius_miles=trade_area_radius,
            target_bank=target_bank,
        )
        ta["branch_id"] = row.get("office_number", row.name)
        features_list.append(ta)

    feat_df = pd.DataFrame(features_list)
    result = valid.merge(feat_df, left_on="office_number", right_on="branch_id", how="left", suffixes=("", "_ta"))
    return result


def build_candidate_features(
    candidates_df: pd.DataFrame,
    branches_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    target_bank: Optional[str] = None,
    trade_area_radius: float = 3.0,
) -> pd.DataFrame:
    """Build features for candidate sites (greenfield / de novo)."""
    features_list = []
    for _, row in candidates_df.iterrows():
        ta = build_trade_area_features(
            row["latitude"], row["longitude"],
            branches_df, demographics_df,
            radius_miles=trade_area_radius,
            target_bank=target_bank,
        )
        ta["candidate_id"] = row.get("candidate_id", row.name)
        features_list.append(ta)
    if not features_list:
        return candidates_df
    feat_df = pd.DataFrame(features_list)
    result = candidates_df.merge(feat_df, on="candidate_id", how="left", suffixes=("", "_ta"))
    return result


def compute_county_competition(sod_df: pd.DataFrame) -> pd.DataFrame:
    """Compute county-level competition metrics from SOD data."""
    if sod_df.empty:
        return pd.DataFrame()
    metrics = sod_df.groupby("county").agg(
        total_deposits=("deposits", "sum"),
        num_branches=("office_number", "count"),
        num_banks=("institution_name", "nunique"),
    ).reset_index()

    hhi_rows = []
    for county in sod_df["county"].unique():
        bank_deps = sod_df[sod_df["county"] == county].groupby("institution_name")["deposits"].sum()
        hhi_rows.append({"county": county, "hhi": calculate_hhi(bank_deps)})
    hhi_df = pd.DataFrame(hhi_rows)
    return metrics.merge(hhi_df, on="county", how="left")


def build_market_adjusted_baseline(
    branches_with_features: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Fit a simple linear model: expected deposits = f(exogenous market features).

    Returns the input df with 'expected_deposits' and 'residual' columns.
    Residual > 0 means outperformance (execution effect).
    """
    from sklearn.linear_model import LinearRegression

    if feature_cols is None:
        feature_cols = [
            "ta_population", "ta_median_income", "ta_competitor_count",
            "ta_total_deposits", "ta_hhi", "branch_age_years",
        ]

    df = branches_with_features.copy()
    available = [c for c in feature_cols if c in df.columns]
    if not available or "deposits" not in df.columns:
        df["expected_deposits"] = np.nan
        df["residual"] = np.nan
        return df

    mask = df[available + ["deposits"]].notna().all(axis=1) & (df["deposits"] > 0)
    train = df[mask].copy()

    if len(train) < 20:
        df["expected_deposits"] = df["deposits"].median() if "deposits" in df.columns else np.nan
        df["residual"] = df["deposits"] - df["expected_deposits"]
        return df

    X = train[available].values
    y = np.log1p(train["deposits"].values)
    model = LinearRegression().fit(X, y)

    df.loc[mask, "expected_deposits"] = np.expm1(model.predict(X))
    df["residual"] = df["deposits"] - df["expected_deposits"]
    df["residual_pct"] = (df["residual"] / df["expected_deposits"] * 100).round(1)

    return df


def clean_county_name(name: str) -> str:
    """Normalize county name for matching between data sources."""
    s = str(name).split(",")[0].strip()
    # Handle county equivalents / naming differences across sources
    # (e.g., Connecticut planning regions in Census vs SOD short names).
    suffixes = [
        " County",
        " Parish",
        " Borough",
        " Census Area",
        " Municipality",
        " Planning Region",
    ]
    for suffix in suffixes:
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    return s.upper()


def compute_per_capita_metrics(
    sod_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
) -> pd.DataFrame:
    """County-level deposits per capita and branches per 10K population."""
    if sod_df.empty or demographics_df.empty:
        return pd.DataFrame()

    county_agg = sod_df.groupby("county").agg(
        total_deposits=("deposits", "sum"),
        branch_count=("office_number", "count"),
        num_banks=("institution_name", "nunique"),
    ).reset_index()

    demo = demographics_df.copy()
    demo["county_clean"] = demo["NAME"].apply(clean_county_name)
    county_agg["county_clean"] = county_agg["county"].apply(clean_county_name)

    merged = county_agg.merge(demo, on="county_clean", how="left", suffixes=("", "_demo"))
    # Keep the SOD county name as canonical; drop the demographics duplicate
    if "county_demo" in merged.columns:
        merged = merged.drop(columns=["county_demo"])
    merged = merged[merged["population"].notna() & (merged["population"] > 0)]

    merged["deposits_per_capita"] = merged["total_deposits"] / merged["population"]
    merged["branches_per_10K"] = (merged["branch_count"] / merged["population"]) * 10_000
    merged["people_per_branch"] = merged["population"] / merged["branch_count"].clip(lower=1)

    return merged
