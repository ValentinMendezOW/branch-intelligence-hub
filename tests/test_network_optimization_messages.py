"""Tests for executive posture messaging in network optimization."""

import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from branch_hub.analysis.network_optimization import classify_top5_posture


def _history(rows):
    return pd.DataFrame(rows)


def test_posture_top5_retained_buffer_shrinking():
    hist = _history([
        {"year": 2020, "rank": 4, "top5_buffer_pp": 1.20},
        {"year": 2021, "rank": 4, "top5_buffer_pp": 0.90},
        {"year": 2022, "rank": 5, "top5_buffer_pp": 0.35},
    ])
    out = classify_top5_posture(hist)
    assert out["posture_class"] == "top5_retained_buffer_shrinking"
    assert out["years_in_top5"] == 3
    assert out["years_observed"] == 3


def test_posture_regained_top5():
    hist = _history([
        {"year": 2020, "rank": 6, "top5_buffer_pp": -0.40},
        {"year": 2021, "rank": 5, "top5_buffer_pp": 0.00},
        {"year": 2022, "rank": 4, "top5_buffer_pp": 0.25},
    ])
    out = classify_top5_posture(hist)
    assert out["posture_class"] == "top5_recovered"
    assert "Recovered" in out["posture_headline"]


def test_posture_outside_top5_closing_gap():
    hist = _history([
        {"year": 2020, "rank": 8, "top5_buffer_pp": -2.10},
        {"year": 2021, "rank": 7, "top5_buffer_pp": -1.50},
        {"year": 2022, "rank": 7, "top5_buffer_pp": -0.95},
    ])
    out = classify_top5_posture(hist)
    assert out["posture_class"] == "outside_top5_closing_gap"
    assert out["top5_buffer_pp_change"] > 0


def test_posture_outside_top5_losing_ground():
    hist = _history([
        {"year": 2020, "rank": 7, "top5_buffer_pp": -0.30},
        {"year": 2021, "rank": 8, "top5_buffer_pp": -0.70},
        {"year": 2022, "rank": 8, "top5_buffer_pp": -1.10},
    ])
    out = classify_top5_posture(hist)
    assert out["posture_class"] == "outside_top5_losing_ground"
    assert out["top5_buffer_pp_change"] < 0
