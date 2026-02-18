"""Tests for distance calculations."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from branch_hub.geo.distance import haversine, haversine_vectorized, pairwise_haversine


def test_haversine_zero_distance():
    assert haversine(40.0, -74.0, 40.0, -74.0) == pytest.approx(0.0, abs=1e-6)


def test_haversine_known_distance():
    # NYC (40.7128, -74.0060) to LA (34.0522, -118.2437) ~ 2,451 miles
    d = haversine(40.7128, -74.0060, 34.0522, -118.2437)
    assert 2400 < d < 2500


def test_haversine_vectorized_matches_scalar():
    lat1, lon1 = 40.0, -74.0
    lats = np.array([40.1, 40.2, 40.3])
    lons = np.array([-74.1, -74.2, -74.3])
    vectorized = haversine_vectorized(lat1, lon1, lats, lons)
    for i in range(3):
        scalar = haversine(lat1, lon1, lats[i], lons[i])
        assert vectorized[i] == pytest.approx(scalar, rel=1e-6)


def test_pairwise_haversine_symmetric():
    lats = np.array([40.0, 40.1, 40.2])
    lons = np.array([-74.0, -74.1, -74.2])
    dm = pairwise_haversine(lats, lons)
    assert dm.shape == (3, 3)
    # Symmetric
    assert dm[0, 1] == pytest.approx(dm[1, 0], rel=1e-6)
    # Diagonal is zero
    assert dm[0, 0] == pytest.approx(0.0, abs=1e-6)


def test_pairwise_haversine_positive():
    lats = np.array([40.0, 41.0])
    lons = np.array([-74.0, -75.0])
    dm = pairwise_haversine(lats, lons)
    assert dm[0, 1] > 0
