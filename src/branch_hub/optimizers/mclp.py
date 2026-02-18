"""Greedy approximation for Maximal Coverage Location Problem (MCLP).

Full MCLP is NP-hard; this greedy approach gives a (1 - 1/e) approximation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

from branch_hub.geo.distance import haversine_vectorized


def greedy_mclp(
    demand_lats: np.ndarray,
    demand_lons: np.ndarray,
    demand_weights: np.ndarray,
    candidate_lats: np.ndarray,
    candidate_lons: np.ndarray,
    n_select: int = 5,
    coverage_radius_miles: float = 3.0,
    existing_lats: Optional[np.ndarray] = None,
    existing_lons: Optional[np.ndarray] = None,
) -> list[int]:
    """Select n_select candidates that maximise weighted demand coverage.

    Args:
        demand_*: demand point locations and weights (e.g., population)
        candidate_*: potential site locations
        n_select: how many to pick
        coverage_radius_miles: a demand point is "covered" if within this radius
        existing_*: already-open branches (pre-cover demand)

    Returns:
        List of selected candidate indices (into candidate arrays).
    """
    n_demand = len(demand_lats)
    covered = np.zeros(n_demand, dtype=bool)

    # Mark demand already covered by existing branches
    if existing_lats is not None and len(existing_lats) > 0:
        for lat, lon in zip(existing_lats, existing_lons):
            dists = haversine_vectorized(lat, lon, demand_lats, demand_lons)
            covered |= (dists <= coverage_radius_miles)

    selected: list[int] = []
    for _ in range(n_select):
        best_idx = -1
        best_gain = -1.0
        for ci in range(len(candidate_lats)):
            if ci in selected:
                continue
            dists = haversine_vectorized(
                candidate_lats[ci], candidate_lons[ci], demand_lats, demand_lons,
            )
            newly_covered = (~covered) & (dists <= coverage_radius_miles)
            gain = float(demand_weights[newly_covered].sum())
            if gain > best_gain:
                best_gain = gain
                best_idx = ci
        if best_idx < 0:
            break
        selected.append(best_idx)
        # Update coverage
        dists = haversine_vectorized(
            candidate_lats[best_idx], candidate_lons[best_idx], demand_lats, demand_lons,
        )
        covered |= (dists <= coverage_radius_miles)

    return selected
