"""H3 hexagonal grid helpers for candidate generation and spatial indexing."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import h3
    H3_AVAILABLE = True
except ImportError:
    H3_AVAILABLE = False
    logger.warning("h3 package not installed; falling back to lat/lon grid")


# Default resolution for branch-level analysis (~1.2 km edge length)
DEFAULT_RES = 7


def latlng_to_h3(lat: float, lng: float, resolution: int = DEFAULT_RES) -> Optional[str]:
    if not H3_AVAILABLE:
        return None
    return h3.latlng_to_cell(lat, lng, resolution)


def h3_to_latlng(h3_index: str) -> tuple[float, float]:
    if not H3_AVAILABLE:
        raise RuntimeError("h3 not available")
    return h3.cell_to_latlng(h3_index)


def generate_h3_grid(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    resolution: int = DEFAULT_RES,
) -> pd.DataFrame:
    """Generate H3 cell centroids covering a bounding box.

    Falls back to a regular lat/lon grid if h3 is not installed.
    """
    if H3_AVAILABLE:
        # Use h3 polygon_to_cells
        polygon = h3.LatLngPoly(
            [(lat_min, lon_min), (lat_min, lon_max),
             (lat_max, lon_max), (lat_max, lon_min)]
        )
        cells = h3.polygon_to_cells(polygon, resolution)
        rows = []
        for cell in cells:
            lat, lng = h3.cell_to_latlng(cell)
            rows.append({"h3_index": cell, "latitude": lat, "longitude": lng})
        return pd.DataFrame(rows)
    else:
        # Fallback: ~1 km grid
        step = 0.009  # ~1 km
        lats = np.arange(lat_min, lat_max, step)
        lons = np.arange(lon_min, lon_max, step)
        grid = np.array(np.meshgrid(lats, lons)).T.reshape(-1, 2)
        return pd.DataFrame(grid, columns=["latitude", "longitude"])


def add_h3_column(df: pd.DataFrame, resolution: int = DEFAULT_RES) -> pd.DataFrame:
    """Add h3_index column to a DataFrame with latitude/longitude."""
    if not H3_AVAILABLE:
        return df
    df = df.copy()
    mask = df["latitude"].notna() & df["longitude"].notna()
    df.loc[mask, "h3_index"] = df.loc[mask].apply(
        lambda r: h3.latlng_to_cell(r["latitude"], r["longitude"], resolution), axis=1
    )
    return df
