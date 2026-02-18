"""Whitespace analysis: banking deserts, coverage gaps, opportunity scoring, threats."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from branch_hub.geo.distance import haversine_vectorized

logger = logging.getLogger(__name__)


def identify_banking_deserts(
    demographics_df: pd.DataFrame,
    branches_df: pd.DataFrame,
    population_threshold: int = 50_000,
    branch_threshold: int = 5,
) -> pd.DataFrame:
    """Identify underserved counties (high population, few branches)."""
    from branch_hub.features.feature_builder import clean_county_name

    branch_counts = branches_df.groupby("county").size().reset_index(name="branch_count")
    branch_counts["county_clean"] = branch_counts["county"].str.strip().str.upper()

    demo = demographics_df.copy()
    demo["county_clean"] = demo["NAME"].apply(clean_county_name)

    merged = demo.merge(branch_counts, on="county_clean", how="left")
    merged["branch_count"] = merged["branch_count"].fillna(0).astype(int)
    merged["people_per_branch"] = (
        merged["population"] / merged["branch_count"].clip(lower=1)
    ).round(0)

    deserts = merged[
        (merged["population"] >= population_threshold)
        & (merged["branch_count"] <= branch_threshold)
    ].sort_values("people_per_branch", ascending=False).copy()

    deserts["is_desert"] = True
    return deserts


def coverage_gap_grid(
    branches_df: pd.DataFrame,
    lat_min: Optional[float] = None,
    lat_max: Optional[float] = None,
    lon_min: Optional[float] = None,
    lon_max: Optional[float] = None,
    resolution_miles: float = 2.0,
    max_distance_miles: float = 10.0,
) -> pd.DataFrame:
    """Generate grid, compute distance to nearest branch, flag coverage gaps."""
    from scipy.spatial import cKDTree

    valid = branches_df.dropna(subset=["latitude", "longitude"])
    if valid.empty:
        return pd.DataFrame()

    # Default to bounding box of branches + buffer
    if lat_min is None:
        lat_min = valid["latitude"].quantile(0.02) - 0.1
    if lat_max is None:
        lat_max = valid["latitude"].quantile(0.98) + 0.1
    if lon_min is None:
        lon_min = valid["longitude"].quantile(0.02) - 0.1
    if lon_max is None:
        lon_max = valid["longitude"].quantile(0.98) + 0.1

    step = resolution_miles / 69.0  # approximate degree per mile
    lats = np.arange(lat_min, lat_max, step)
    lons = np.arange(lon_min, lon_max, step)

    # Cap grid size to avoid memory issues
    if len(lats) * len(lons) > 50_000:
        step_adj = step * np.sqrt(len(lats) * len(lons) / 50_000)
        lats = np.arange(lat_min, lat_max, step_adj)
        lons = np.arange(lon_min, lon_max, step_adj)

    grid_lats, grid_lons = np.meshgrid(lats, lons)
    grid_lats = grid_lats.flatten()
    grid_lons = grid_lons.flatten()

    # KDTree for fast nearest-branch query
    branch_coords = np.radians(valid[["latitude", "longitude"]].values)
    tree = cKDTree(branch_coords)

    grid_rad = np.radians(np.column_stack([grid_lats, grid_lons]))
    distances, _ = tree.query(grid_rad, k=1)
    dist_miles = distances * 3959

    result = pd.DataFrame({
        "latitude": grid_lats,
        "longitude": grid_lons,
        "nearest_branch_miles": dist_miles,
        "is_gap": dist_miles > max_distance_miles,
    })
    return result


def opportunity_scoring(
    demographics_df: pd.DataFrame,
    branches_df: pd.DataFrame,
    weights: Optional[dict] = None,
) -> pd.DataFrame:
    """Multi-factor county opportunity scoring (0-100 scale)."""
    from sklearn.preprocessing import StandardScaler
    from branch_hub.features.feature_builder import clean_county_name

    if demographics_df.empty:
        return pd.DataFrame()

    if weights is None:
        weights = {
            "median_income": 0.25,
            "population": 0.20,
            "pct_high_income": 0.20,
            "median_home_value": 0.15,
            "college_educated": 0.10,
            "unemployment_rate": -0.10,  # negative = lower unemployment is better
        }

    demo = demographics_df.copy()
    available_features = {k: v for k, v in weights.items() if k in demo.columns}
    if not available_features:
        return demo

    feature_cols = list(available_features.keys())
    clean = demo[feature_cols].fillna(0).values
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean)

    weight_array = np.array([available_features[f] for f in feature_cols])
    raw_scores = scaled @ weight_array

    # Normalize to 0-100
    mn, mx = raw_scores.min(), raw_scores.max()
    if mx > mn:
        demo["opportunity_score"] = ((raw_scores - mn) / (mx - mn) * 100).round(1)
    else:
        demo["opportunity_score"] = 50.0

    # Competition-adjust: penalize counties with many existing branches
    branch_counts = branches_df.groupby("county").size().reset_index(name="existing_branches")
    branch_counts["county_clean"] = branch_counts["county"].str.strip().str.upper()
    demo["county_clean"] = demo["NAME"].apply(clean_county_name)

    demo = demo.merge(branch_counts[["county_clean", "existing_branches"]], on="county_clean", how="left")
    demo["existing_branches"] = demo["existing_branches"].fillna(0)
    demo["adjusted_opportunity_score"] = (
        demo["opportunity_score"] / (1 + np.log1p(demo["existing_branches"]))
    ).round(1)

    return demo.sort_values("adjusted_opportunity_score", ascending=False).reset_index(drop=True)


def competitive_threats(
    branches_df: pd.DataFrame,
    target_bank: str,
    radius_miles: float = 5.0,
) -> pd.DataFrame:
    """Radius-based competitor counting per target bank branch."""
    from scipy.spatial import cKDTree

    target = branches_df[
        branches_df["institution_name"].str.contains(target_bank, case=False, na=False)
    ].dropna(subset=["latitude", "longitude"]).copy()

    competitors = branches_df[
        ~branches_df["institution_name"].str.contains(target_bank, case=False, na=False)
    ].dropna(subset=["latitude", "longitude"])

    if target.empty or competitors.empty:
        target["competitors_within_radius"] = 0
        target["threat_level"] = "Low"
        return target

    comp_coords = np.radians(competitors[["latitude", "longitude"]].values)
    tree = cKDTree(comp_coords)

    target_coords = np.radians(target[["latitude", "longitude"]].values)
    radius_rad = radius_miles / 3959

    counts = []
    for coord in target_coords:
        nearby = tree.query_ball_point(coord, radius_rad)
        counts.append(len(nearby))

    target["competitors_within_radius"] = counts

    def classify(n):
        if n <= 2:
            return "Low"
        if n <= 5:
            return "Medium"
        if n <= 10:
            return "High"
        return "Very High"

    target["threat_level"] = target["competitors_within_radius"].apply(classify)
    return target


def market_share_by_county(
    branches_df: pd.DataFrame,
    target_bank: str,
) -> pd.DataFrame:
    """Deposit and branch market share by county."""
    if branches_df.empty:
        return pd.DataFrame()

    county_totals = branches_df.groupby("county").agg(
        total_branches=("institution_name", "count"),
        total_market_deposits=("deposits", "sum"),
    ).reset_index()

    target = branches_df[
        branches_df["institution_name"].str.contains(target_bank, case=False, na=False)
    ]
    target_agg = target.groupby("county").agg(
        target_branches=("institution_name", "count"),
        target_deposits=("deposits", "sum"),
    ).reset_index()

    merged = county_totals.merge(target_agg, on="county", how="left")
    merged["target_branches"] = merged["target_branches"].fillna(0).astype(int)
    merged["target_deposits"] = merged["target_deposits"].fillna(0)

    merged["branch_market_share"] = (
        merged["target_branches"] / merged["total_branches"] * 100
    ).round(1)
    merged["deposit_market_share"] = np.where(
        merged["total_market_deposits"] > 0,
        (merged["target_deposits"] / merged["total_market_deposits"] * 100).round(1),
        0,
    )

    return merged.sort_values("deposit_market_share", ascending=False).reset_index(drop=True)
