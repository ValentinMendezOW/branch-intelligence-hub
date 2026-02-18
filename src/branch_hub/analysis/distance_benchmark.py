"""Shared distance benchmarking utilities for branch network diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from branch_hub.geo.distance import pairwise_haversine


def get_market_options(
    branches_df: pd.DataFrame,
    target_bank: str,
    market_col: str = "county",
) -> list[str]:
    """Return sorted market values for target bank branches."""
    if branches_df.empty or market_col not in branches_df.columns:
        return []
    target = branches_df[
        branches_df["institution_name"].str.contains(target_bank, case=False, na=False)
    ]
    return sorted(
        [m for m in target[market_col].dropna().astype(str).unique().tolist() if m]
    )


def nearest_within_group(df: pd.DataFrame) -> pd.Series:
    """Nearest-neighbor distance in miles for each row within a branch set."""
    valid = df.dropna(subset=["latitude", "longitude"]).copy()
    if len(valid) < 2:
        return pd.Series(dtype=float)

    coords_rad = np.radians(valid[["latitude", "longitude"]].values)
    tree = cKDTree(coords_rad)
    distances, _ = tree.query(coords_rad, k=2)
    nearest = distances[:, 1] * 3959.0  # radians to miles
    return pd.Series(nearest, index=valid.index, name="nearest_miles")


def nearest_to_other_group(source_df: pd.DataFrame, other_df: pd.DataFrame) -> pd.Series:
    """Nearest distance from each source branch to any branch in other group."""
    source = source_df.dropna(subset=["latitude", "longitude"]).copy()
    other = other_df.dropna(subset=["latitude", "longitude"]).copy()
    if source.empty or other.empty:
        return pd.Series(dtype=float)

    other_rad = np.radians(other[["latitude", "longitude"]].values)
    source_rad = np.radians(source[["latitude", "longitude"]].values)
    tree = cKDTree(other_rad)
    distances, _ = tree.query(source_rad, k=1)
    nearest = distances * 3959.0  # radians to miles
    return pd.Series(nearest, index=source.index, name="nearest_other_miles")


def pairwise_distance_matrix(
    df: pd.DataFrame,
    label_col: str = "branch_name",
    max_branches: int = 35,
) -> pd.DataFrame:
    """Pairwise distance matrix in miles for a branch set."""
    valid = df.dropna(subset=["latitude", "longitude"]).copy()
    if max_branches and len(valid) > max_branches:
        valid = valid.head(max_branches)
    if len(valid) < 2:
        return pd.DataFrame()

    coords = valid[["latitude", "longitude"]].values
    dm = pairwise_haversine(coords[:, 0], coords[:, 1])
    labels = valid[label_col].fillna("Branch").astype(str).tolist() if label_col in valid.columns else ["Branch"] * len(valid)
    labels = [f"{name[:28]} #{i + 1}" for i, name in enumerate(labels)]
    return pd.DataFrame(dm, index=labels, columns=labels)


def mean_miles(series: pd.Series) -> float:
    if series.empty:
        return np.nan
    return float(series.mean())


def format_miles(value: float) -> str:
    return f"{value:.2f} mi" if pd.notna(value) else "N/A"


def distance_insights(
    own_market_mean: float,
    own_all_mean: float,
    comp_market_mean: float,
    comp_all_mean: float,
    tgt_comp_market_mean: float,
    tgt_comp_all_mean: float,
) -> list[str]:
    """Derive short interpretation bullets from distance benchmark metrics."""
    insights: list[str] = []

    if pd.notna(own_market_mean) and pd.notna(own_all_mean):
        if own_market_mean < own_all_mean * 0.8:
            insights.append("Target bank network is materially denser in this market than its statewide pattern.")
        elif own_market_mean > own_all_mean * 1.2:
            insights.append("Target bank spacing is looser in this market than statewide, suggesting coverage gaps.")

    if pd.notna(comp_market_mean) and pd.notna(comp_all_mean):
        if comp_market_mean < comp_all_mean * 0.8:
            insights.append("Competitor networks are tighter here than statewide, indicating concentrated local rivalry.")
        elif comp_market_mean > comp_all_mean * 1.2:
            insights.append("Competitor spacing is wider here than statewide, implying a less saturated local footprint.")

    if pd.notna(tgt_comp_market_mean) and pd.notna(own_market_mean):
        if tgt_comp_market_mean < own_market_mean:
            insights.append("Target branches are closer to competitor branches than to their own peers in this market; competitive pressure likely dominates cannibalization.")
        else:
            insights.append("Target branches are closer to own peers than to competitors in this market; overlap optimization is likely the larger lever.")

    if pd.notna(tgt_comp_market_mean) and pd.notna(tgt_comp_all_mean):
        if tgt_comp_market_mean < tgt_comp_all_mean * 0.85:
            insights.append("Target-to-competitor proximity is tighter in this market versus statewide, indicating a local defense priority.")

    return insights


def build_branch_distance_benchmark(
    branches_df: pd.DataFrame,
    target_bank: str,
    selected_market: str,
    market_col: str = "county",
) -> dict:
    """Compute all benchmark series and means for a selected market vs statewide."""
    target_mask = branches_df["institution_name"].str.contains(target_bank, case=False, na=False)
    target_geo = branches_df[target_mask].dropna(subset=["latitude", "longitude"]).copy()
    competitor_geo = branches_df[~target_mask].dropna(subset=["latitude", "longitude"]).copy()

    target_market = target_geo[target_geo[market_col] == selected_market] if market_col in target_geo.columns else target_geo.iloc[0:0]
    competitor_market = competitor_geo[competitor_geo[market_col] == selected_market] if market_col in competitor_geo.columns else competitor_geo.iloc[0:0]

    own_nearest_all = nearest_within_group(target_geo)
    own_nearest_market = nearest_within_group(target_market)
    comp_nearest_all = nearest_within_group(competitor_geo)
    comp_nearest_market = nearest_within_group(competitor_market)
    tgt_comp_all = nearest_to_other_group(target_geo, competitor_geo)
    tgt_comp_market = nearest_to_other_group(target_market, competitor_market)

    return {
        "target_geo": target_geo,
        "competitor_geo": competitor_geo,
        "target_market": target_market,
        "competitor_market": competitor_market,
        "own_nearest_all": own_nearest_all,
        "own_nearest_market": own_nearest_market,
        "comp_nearest_all": comp_nearest_all,
        "comp_nearest_market": comp_nearest_market,
        "tgt_comp_all": tgt_comp_all,
        "tgt_comp_market": tgt_comp_market,
        "own_all_mean": mean_miles(own_nearest_all),
        "own_market_mean": mean_miles(own_nearest_market),
        "comp_all_mean": mean_miles(comp_nearest_all),
        "comp_market_mean": mean_miles(comp_nearest_market),
        "tgt_comp_all_mean": mean_miles(tgt_comp_all),
        "tgt_comp_market_mean": mean_miles(tgt_comp_market),
    }
