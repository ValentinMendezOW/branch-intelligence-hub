"""Tests for backtest matching logic."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from branch_hub.utils.evaluation import hit_rate_at_n, mape, mae, bias


def test_hit_rate_perfect_match():
    """All recommendations match actual openings exactly."""
    recs = np.array([[40.7, -74.0], [40.8, -74.1]])
    actuals = np.array([[40.7, -74.0], [40.8, -74.1]])
    result = hit_rate_at_n(recs, actuals, match_radius_miles=1.0)
    assert result["hit_rate"] == 1.0
    assert result["recall"] == 1.0


def test_hit_rate_no_match():
    """No recommendations are near actual openings."""
    recs = np.array([[40.7, -74.0]])
    actuals = np.array([[35.0, -80.0]])  # very far
    result = hit_rate_at_n(recs, actuals, match_radius_miles=3.0)
    assert result["hit_rate"] == 0.0
    assert result["recall"] == 0.0


def test_hit_rate_partial():
    """Some match, some don't."""
    recs = np.array([[40.7, -74.0], [35.0, -80.0], [40.8, -74.1]])
    actuals = np.array([[40.701, -74.001]])  # close to first rec
    result = hit_rate_at_n(recs, actuals, match_radius_miles=3.0)
    assert result["hits"] == 1
    assert result["recall"] == 1.0  # the one actual was matched


def test_hit_rate_at_n_limit():
    """Only consider top-N recommendations."""
    recs = np.array([[40.7, -74.0], [35.0, -80.0], [40.8, -74.1]])
    actuals = np.array([[40.8, -74.1]])  # matches 3rd rec
    result = hit_rate_at_n(recs, actuals, match_radius_miles=1.0, n=2)
    # Only top 2 recs considered; 3rd (the match) is excluded
    assert result["hits"] == 0


def test_mape_basic():
    actual = np.array([100.0, 200.0, 300.0])
    predicted = np.array([110.0, 180.0, 330.0])
    result = mape(actual, predicted)
    assert 0 < result < 20


def test_mae_basic():
    actual = np.array([100.0, 200.0])
    predicted = np.array([110.0, 190.0])
    assert mae(actual, predicted) == 10.0


def test_bias_over_predict():
    actual = np.array([100.0, 200.0])
    predicted = np.array([150.0, 250.0])
    assert bias(actual, predicted) == 50.0
