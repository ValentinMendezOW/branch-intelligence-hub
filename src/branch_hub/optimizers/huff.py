"""Huff gravity model for trade-area allocation and cannibalization estimation."""

import numpy as np
import pandas as pd
from typing import Optional

from branch_hub.geo.distance import haversine_vectorized


def huff_probabilities(
    site_lat: float,
    site_lon: float,
    branch_lats: np.ndarray,
    branch_lons: np.ndarray,
    branch_attractiveness: Optional[np.ndarray] = None,
    distance_decay: float = 2.0,
    include_site: bool = True,
    site_attractiveness: float = 1.0,
) -> np.ndarray:
    """Compute Huff-model probability of each branch capturing demand from a point.

    P(j) = A_j / d_j^beta  /  sum_k(A_k / d_k^beta)

    Args:
        site_lat/lon: demand point (e.g., population centroid)
        branch_lats/lons: existing branch locations
        branch_attractiveness: attractiveness weights (e.g., sq ft, deposits); defaults to 1
        distance_decay: beta parameter (higher = more distance-sensitive)
        include_site: if True, adds the proposed site itself to the denominator
        site_attractiveness: attractiveness of proposed site

    Returns:
        Array of probabilities for each branch (sums to <=1). If include_site=True,
        the last element is the probability for the proposed site.
    """
    dists = haversine_vectorized(site_lat, site_lon, branch_lats, branch_lons)
    dists = np.maximum(dists, 0.1)  # avoid division by zero

    if branch_attractiveness is None:
        branch_attractiveness = np.ones(len(branch_lats))

    utilities = branch_attractiveness / (dists ** distance_decay)

    if include_site:
        # proposed site: distance=0 from itself isn't meaningful here;
        # this function calculates probability from demand point's perspective
        site_dist = 0.1  # minimal self-distance
        site_util = site_attractiveness / (site_dist ** distance_decay)
        all_utils = np.append(utilities, site_util)
    else:
        all_utils = utilities

    total = all_utils.sum()
    if total == 0:
        return np.zeros(len(all_utils))
    return all_utils / total


def estimate_cannibalization(
    new_lat: float,
    new_lon: float,
    own_branch_lats: np.ndarray,
    own_branch_lons: np.ndarray,
    own_branch_deposits: np.ndarray,
    expected_gross_deposits: float,
    distance_decay: float = 2.0,
) -> dict:
    """Estimate cannibalization from a new branch on existing own-network branches.

    Uses a simplified Huff/gravity approach:
    For each existing branch, estimate what fraction of its deposits
    would be "stolen" by the new branch based on distance.

    Returns:
        dict with gross, cannibalized, net_incremental deposits.
    """
    if len(own_branch_lats) == 0:
        return {
            "gross_deposits": expected_gross_deposits,
            "cannibalized": 0.0,
            "net_incremental": expected_gross_deposits,
            "cannibalization_pct": 0.0,
        }

    dists = haversine_vectorized(new_lat, new_lon, own_branch_lats, own_branch_lons)
    # For each existing branch, estimate share the new branch would take
    # Using a simple decay: share_stolen = 1 / (1 + dist^decay)
    steal_fractions = 1.0 / (1.0 + dists ** distance_decay)
    stolen_deposits = own_branch_deposits * steal_fractions
    total_cannibalized = float(np.sum(stolen_deposits))

    # Cap at gross
    total_cannibalized = min(total_cannibalized, expected_gross_deposits * 0.8)

    return {
        "gross_deposits": expected_gross_deposits,
        "cannibalized": total_cannibalized,
        "net_incremental": expected_gross_deposits - total_cannibalized,
        "cannibalization_pct": total_cannibalized / expected_gross_deposits * 100 if expected_gross_deposits > 0 else 0,
    }
