"""Tests for HHI (Herfindahl-Hirschman Index) calculation."""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from branch_hub.features.feature_builder import calculate_hhi


def test_hhi_monopoly():
    """Single bank = HHI of 10000."""
    deposits = pd.Series([1_000_000])
    assert calculate_hhi(deposits) == pytest.approx(10000.0)


def test_hhi_duopoly_equal():
    """Two equal banks = HHI of 5000."""
    deposits = pd.Series([500_000, 500_000])
    assert calculate_hhi(deposits) == pytest.approx(5000.0)


def test_hhi_perfect_competition():
    """100 equal banks = HHI of 100."""
    deposits = pd.Series([10_000] * 100)
    assert calculate_hhi(deposits) == pytest.approx(100.0)


def test_hhi_zero_deposits():
    deposits = pd.Series([0, 0, 0])
    assert calculate_hhi(deposits) == 0.0


def test_hhi_empty():
    deposits = pd.Series([], dtype=float)
    assert calculate_hhi(deposits) == 0.0


def test_hhi_asymmetric():
    """One large + many small."""
    deposits = pd.Series([900_000] + [10_000] * 10)
    hhi = calculate_hhi(deposits)
    # Dominant player has ~90% share => HHI > 8000
    assert hhi > 8000
