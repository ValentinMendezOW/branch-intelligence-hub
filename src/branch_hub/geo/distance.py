"""Distance calculations: haversine and optional ORS drive-time."""

import numpy as np
from typing import Optional
import requests
import logging

logger = logging.getLogger(__name__)

EARTH_RADIUS_MILES = 3_959.0


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles between two points."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return EARTH_RADIUS_MILES * 2 * np.arcsin(np.sqrt(a))


def haversine_vectorized(
    lat1: float,
    lon1: float,
    lat2_arr: np.ndarray,
    lon2_arr: np.ndarray,
) -> np.ndarray:
    """Haversine distance from one point to an array of points (miles)."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2_arr)
    lon2_r = np.radians(lon2_arr)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return EARTH_RADIUS_MILES * 2 * np.arcsin(np.sqrt(a))


def pairwise_haversine(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Return N x N distance matrix in miles."""
    n = len(lats)
    lats_r = np.radians(lats)
    lons_r = np.radians(lons)
    lat1 = lats_r[:, None]
    lat2 = lats_r[None, :]
    lon1 = lons_r[:, None]
    lon2 = lons_r[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return EARTH_RADIUS_MILES * 2 * np.arcsin(np.sqrt(a))


def get_isochrone(
    lat: float,
    lon: float,
    minutes: int = 10,
    api_key: Optional[str] = None,
    profile: str = "driving-car",
) -> Optional[dict]:
    """Get drive-time isochrone from OpenRouteService. Returns GeoJSON feature or None."""
    if not api_key:
        return None
    try:
        url = f"https://api.openrouteservice.org/v2/isochrones/{profile}"
        headers = {"Authorization": api_key, "Content-Type": "application/json"}
        body = {"locations": [[lon, lat]], "range": [minutes * 60], "range_type": "time"}
        resp = requests.post(url, json=body, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if "features" in data and data["features"]:
            return data["features"][0]
    except Exception as e:
        logger.warning("ORS isochrone failed: %s", e)
    return None


def approx_drive_radius_miles(minutes: int) -> float:
    """Rough fallback: ~30 mph average -> 0.5 mi/min."""
    return minutes * 0.5
