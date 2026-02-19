"""Trade-area construction: drive-time isochrones or haversine circles."""

import numpy as np
import pandas as pd
from typing import Optional

from branch_hub.geo.distance import (
    haversine_vectorized,
    approx_drive_radius_miles,
    get_isochrone,
)


def build_trade_area_features(
    center_lat: float,
    center_lon: float,
    branches_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    radius_miles: float = 3.0,
    target_bank: Optional[str] = None,
) -> dict:
    """Compute trade-area features around a point.

    Returns dict of feature values for the trade area.
    """
    # Branches within radius
    valid = branches_df.dropna(subset=["latitude", "longitude"])
    if valid.empty:
        return _empty_ta(center_lat, center_lon, radius_miles)

    dists = haversine_vectorized(
        center_lat, center_lon,
        valid["latitude"].values, valid["longitude"].values,
    )
    nearby = valid[dists <= radius_miles].copy()
    nearby["_dist"] = dists[dists <= radius_miles]

    competitor_count = len(nearby)
    own_count = 0
    if target_bank and "institution_name" in nearby.columns:
        own_mask = nearby["institution_name"].str.contains(target_bank, case=False, na=False)
        own_count = int(own_mask.sum())
        competitor_count = len(nearby) - own_count

    # Deposits HHI in trade area
    hhi = 0.0
    if "deposits" in nearby.columns and nearby["deposits"].sum() > 0:
        bank_deps = nearby.groupby("institution_name")["deposits"].sum()
        shares = bank_deps / bank_deps.sum() * 100
        hhi = float((shares ** 2).sum())

    # Demographics - aggregate from county-level as rough proxy
    ta_pop = 0.0
    ta_hh = 0.0
    ta_income = 0.0
    if demographics_df is not None and not demographics_df.empty:
        # Use the counties of nearby branches as proxy
        if "county" in nearby.columns:
            counties = (
                nearby["county"]
                .astype(str)
                .str.replace(" County", "", regex=False)
                .str.strip()
                .str.upper()
                .unique()
            )
            demo = demographics_df.copy()
            demo["county_clean"] = (
                demo["NAME"]
                .astype(str)
                .str.replace(" County", "", regex=False)
                .str.split(",")
                .str[0]
                .str.strip()
                .str.upper()
            )
            matched = demo[demo["county_clean"].isin(counties)]
            if not matched.empty:
                ta_pop = float(matched["population"].sum())
                if "total_households" in matched.columns:
                    ta_hh = float(matched["total_households"].sum())
                ta_income = float(matched["median_income"].median())

    # Distance-weighted competitor intensity
    comp_mask = (
        ~nearby["institution_name"].str.contains(target_bank, case=False, na=False)
        if target_bank else pd.Series(True, index=nearby.index)
    )
    comp_dists = nearby.loc[comp_mask, "_dist"].values
    dist_weighted_intensity = float(np.sum(1.0 / (1.0 + comp_dists))) if len(comp_dists) > 0 else 0.0

    return {
        "latitude": center_lat,
        "longitude": center_lon,
        "radius_miles": radius_miles,
        "ta_population": ta_pop,
        "ta_households": ta_hh,
        "ta_median_income": ta_income,
        "ta_competitor_count": competitor_count,
        "ta_own_count": own_count,
        "ta_total_branches": len(nearby),
        "ta_hhi": hhi,
        "ta_dist_weighted_intensity": dist_weighted_intensity,
        "ta_total_deposits": float(nearby["deposits"].sum()) if "deposits" in nearby.columns else 0.0,
        "nearest_own_miles": float(nearby.loc[
            nearby["institution_name"].str.contains(target_bank, case=False, na=False), "_dist"
        ].min()) if target_bank and own_count > 0 else np.nan,
    }


def _empty_ta(lat, lon, radius):
    return {
        "latitude": lat, "longitude": lon, "radius_miles": radius,
        "ta_population": 0, "ta_households": 0, "ta_median_income": 0,
        "ta_competitor_count": 0, "ta_own_count": 0, "ta_total_branches": 0,
        "ta_hhi": 0, "ta_dist_weighted_intensity": 0, "ta_total_deposits": 0,
        "nearest_own_miles": np.nan,
    }
