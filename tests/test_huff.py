"""Tests for Huff gravity allocation probabilities."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from branch_hub.optimizers.huff import huff_probabilities, estimate_cannibalization


def test_huff_probabilities_sum_to_one():
    """Huff probabilities must sum to 1.0."""
    probs = huff_probabilities(
        site_lat=40.7, site_lon=-74.0,
        branch_lats=np.array([40.71, 40.72, 40.73]),
        branch_lons=np.array([-74.01, -74.02, -74.03]),
        include_site=True,
    )
    assert probs.sum() == pytest.approx(1.0, abs=1e-6)


def test_huff_probabilities_no_site():
    """Without including site, probabilities still sum to 1."""
    probs = huff_probabilities(
        site_lat=40.7, site_lon=-74.0,
        branch_lats=np.array([40.71, 40.72]),
        branch_lons=np.array([-74.01, -74.02]),
        include_site=False,
    )
    assert probs.sum() == pytest.approx(1.0, abs=1e-6)


def test_huff_closer_branch_higher_probability():
    """Closer branch should get higher probability."""
    probs = huff_probabilities(
        site_lat=40.7, site_lon=-74.0,
        branch_lats=np.array([40.701, 40.8]),  # first is much closer
        branch_lons=np.array([-74.001, -74.1]),
        include_site=False,
    )
    assert probs[0] > probs[1]


def test_huff_all_positive():
    probs = huff_probabilities(
        site_lat=40.7, site_lon=-74.0,
        branch_lats=np.array([40.71, 40.72, 40.73]),
        branch_lons=np.array([-74.01, -74.02, -74.03]),
    )
    assert (probs >= 0).all()


def test_cannibalization_no_own_branches():
    result = estimate_cannibalization(
        40.7, -74.0,
        np.array([]), np.array([]),
        np.array([]),
        expected_gross_deposits=10_000_000,
    )
    assert result["net_incremental"] == 10_000_000
    assert result["cannibalized"] == 0


def test_cannibalization_nearby_branch():
    result = estimate_cannibalization(
        40.7, -74.0,
        np.array([40.701]),  # very close
        np.array([-74.001]),
        np.array([5_000_000]),
        expected_gross_deposits=10_000_000,
    )
    assert result["cannibalized"] > 0
    assert result["net_incremental"] < 10_000_000
    assert result["net_incremental"] > 0
