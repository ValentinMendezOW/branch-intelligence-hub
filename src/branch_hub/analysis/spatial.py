"""Spatial analysis: isochrones, cannibalization detection, fair-share, expansion."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from geographiclib.geodesic import Geodesic

from branch_hub.geo.distance import haversine_vectorized, get_isochrone

logger = logging.getLogger(__name__)


def _ring_area_sq_m(ring_coords: list) -> float:
    """Compute geodesic area (m^2) of a single linear ring [lon, lat] coords."""
    if not ring_coords:
        return 0.0
    poly = Geodesic.WGS84.Polygon()
    for lon, lat in ring_coords:
        if lon is None or lat is None:
            continue
        poly.AddPoint(float(lat), float(lon))
    _, _, area_sq_m = poly.Compute(False, True)
    return float(abs(area_sq_m))


def _geometry_area_sq_m(geometry: dict) -> float:
    """Compute geodesic area (m^2) for GeoJSON Polygon/MultiPolygon."""
    if not geometry:
        return 0.0
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if gtype == "Polygon":
        if not coords:
            return 0.0
        outer = _ring_area_sq_m(coords[0])
        holes = sum(_ring_area_sq_m(r) for r in coords[1:]) if len(coords) > 1 else 0.0
        return max(0.0, outer - holes)
    if gtype == "MultiPolygon":
        total = 0.0
        for poly in coords:
            if not poly:
                continue
            outer = _ring_area_sq_m(poly[0])
            holes = sum(_ring_area_sq_m(r) for r in poly[1:]) if len(poly) > 1 else 0.0
            total += max(0.0, outer - holes)
        return total
    return 0.0


def drive_time_catchment(
    lat: float,
    lon: float,
    branches_df: pd.DataFrame,
    target_bank: Optional[str] = None,
    minutes: int = 10,
    api_key: Optional[str] = None,
) -> dict:
    """Compute drive-time catchment with ORS isochrone or haversine fallback.

    Returns dict with method, radius, geojson, branches_within, competitor_count.
    """
    geojson = None
    radius_miles = minutes * 0.5  # 30 mph avg fallback
    method = "haversine"
    area_sq_miles = np.pi * radius_miles ** 2
    branches_within = pd.DataFrame()

    if api_key:
        geojson = get_isochrone(lat, lon, minutes, api_key)

    # Find branches within the catchment
    valid = branches_df.dropna(subset=["latitude", "longitude"])
    if geojson:
        try:
            from shapely.geometry import shape, Point
            polygon = shape(geojson["geometry"])
            if not valid.empty:
                within_mask = valid.apply(
                    lambda r: polygon.contains(Point(r["longitude"], r["latitude"])), axis=1
                )
                branches_within = valid[within_mask].copy()
            else:
                branches_within = pd.DataFrame()
            method = "ors"
            # ORS may omit `properties.area`; compute from geometry when missing.
            area_sq_m = float(geojson.get("properties", {}).get("area") or 0.0)
            if area_sq_m <= 0:
                area_sq_m = _geometry_area_sq_m(geojson.get("geometry", {}))
            if area_sq_m > 0:
                area_sq_miles = area_sq_m / 2_589_988.11
            else:
                area_sq_miles = np.pi * radius_miles ** 2
        except Exception as e:
            logger.warning("Shapely containment check failed: %s, falling back to haversine", e)
            geojson = None

    if geojson is None:
        # Haversine circle fallback
        if not valid.empty:
            dists = haversine_vectorized(lat, lon, valid["latitude"].values, valid["longitude"].values)
            branches_within = valid[dists <= radius_miles].copy()
            if not branches_within.empty:
                branches_within["distance_miles"] = dists[dists <= radius_miles]
        else:
            branches_within = pd.DataFrame()
        method = "haversine"
        area_sq_miles = np.pi * radius_miles ** 2

    competitor_count = 0
    own_count = 0
    if not branches_within.empty and target_bank:
        own_mask = branches_within["institution_name"].str.contains(target_bank, case=False, na=False)
        own_count = int(own_mask.sum())
        competitor_count = len(branches_within) - own_count

    return {
        "method": method,
        "radius_miles": radius_miles,
        "area_sq_miles": area_sq_miles,
        "geojson": geojson,
        "branches_within": branches_within,
        "competitor_count": competitor_count,
        "own_count": own_count,
        "unique_banks": branches_within["institution_name"].nunique() if not branches_within.empty else 0,
    }


def detect_cannibalization(
    branches_df: pd.DataFrame,
    target_bank: str,
) -> pd.DataFrame:
    """Detect same-bank branch overlap using cKDTree.

    Returns target bank branches with cannibalization_risk classification.
    """
    from scipy.spatial import cKDTree

    target = branches_df[
        branches_df["institution_name"].str.contains(target_bank, case=False, na=False)
    ].dropna(subset=["latitude", "longitude"]).copy()

    if len(target) < 2:
        target["nearest_same_bank_distance"] = np.nan
        target["cannibalization_risk"] = "None (>5mi)"
        target["nearest_same_bank_name"] = ""
        return target

    coords_rad = np.radians(target[["latitude", "longitude"]].values)
    tree = cKDTree(coords_rad)
    distances, indices = tree.query(coords_rad, k=2)

    # k=2: self is index 0, nearest other is index 1
    nearest_miles = distances[:, 1] * 3959  # radians to miles
    nearest_idx = indices[:, 1]

    target["nearest_same_bank_distance"] = nearest_miles
    target["nearest_same_bank_name"] = target.iloc[nearest_idx]["branch_name"].values

    def classify(d):
        if d < 1:
            return "High (<1mi)"
        if d < 3:
            return "Medium (1-3mi)"
        if d < 5:
            return "Low (3-5mi)"
        return "None (>5mi)"

    target["cannibalization_risk"] = target["nearest_same_bank_distance"].apply(classify)
    return target


def fair_share_analysis(
    branches_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    target_bank: str,
    groupby: str = "county",
) -> pd.DataFrame:
    """Calculate expected vs actual branches per county."""
    valid = branches_df.dropna(subset=["latitude", "longitude"])
    if valid.empty:
        return pd.DataFrame()

    county_stats = valid.groupby(groupby).agg(
        total_branches=("institution_name", "count"),
        num_banks=("institution_name", "nunique"),
    ).reset_index()

    target_branches = valid[
        valid["institution_name"].str.contains(target_bank, case=False, na=False)
    ].groupby(groupby).size().reset_index(name="target_branches")

    merged = county_stats.merge(target_branches, on=groupby, how="left")
    merged["target_branches"] = merged["target_branches"].fillna(0).astype(int)
    merged["fair_share"] = (merged["total_branches"] / merged["num_banks"]).round(1)
    merged["branch_gap"] = (merged["fair_share"] - merged["target_branches"]).round(1)
    merged["market_share_pct"] = (
        merged["target_branches"] / merged["total_branches"] * 100
    ).round(1)

    # Opportunity scoring
    merged["opportunity_score"] = (
        merged["branch_gap"] * 50
        + merged["total_branches"] * 10
        - merged["num_banks"] * 20
    )

    # Merge demographics
    if not demographics_df.empty:
        from branch_hub.features.feature_builder import clean_county_name
        demo = demographics_df.copy()
        demo["county_clean"] = demo["NAME"].apply(clean_county_name)
        merged["county_clean"] = merged[groupby].str.strip().str.upper()
        merged = merged.merge(
            demo[["county_clean", "population", "median_income"]],
            on="county_clean", how="left",
        )
        merged["opportunity_score"] = merged["opportunity_score"] + merged["population"].fillna(0) / 10_000

    return merged.sort_values("opportunity_score", ascending=False).reset_index(drop=True)


def identify_expansion_opportunities(
    branches_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    target_bank: str,
    min_population: int = 50_000,
) -> pd.DataFrame:
    """Counties with zero target bank presence but competitor activity."""
    valid = branches_df.dropna(subset=["latitude", "longitude"])
    if valid.empty:
        return pd.DataFrame()

    target_counties = set(
        valid[valid["institution_name"].str.contains(target_bank, case=False, na=False)]["county"].unique()
    )

    county_stats = valid.groupby("county").agg(
        total_branches=("institution_name", "count"),
        num_banks=("institution_name", "nunique"),
    ).reset_index()

    # Zero-presence counties
    opportunities = county_stats[~county_stats["county"].isin(target_counties)].copy()

    # Merge demographics
    if not demographics_df.empty:
        from branch_hub.features.feature_builder import clean_county_name
        demo = demographics_df.copy()
        demo["county_clean"] = demo["NAME"].apply(clean_county_name)
        opportunities["county_clean"] = opportunities["county"].str.strip().str.upper()
        opportunities = opportunities.merge(
            demo[["county_clean", "population", "median_income"]],
            on="county_clean", how="left",
        )
        if min_population > 0:
            opportunities = opportunities[opportunities["population"].fillna(0) >= min_population]

    opportunities["expansion_score"] = (
        opportunities["total_branches"] * 100
        - opportunities["num_banks"] * 30
        + opportunities.get("population", pd.Series(0, index=opportunities.index)).fillna(0) / 1_000
    )

    return opportunities.sort_values("expansion_score", ascending=False).reset_index(drop=True)
