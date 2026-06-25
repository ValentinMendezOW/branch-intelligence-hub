"""Consistency tests for branch-deficit outputs in network optimization."""

import math
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from branch_hub.analysis.network_optimization import compute_gap_analysis


def _panel_single_year() -> pd.DataFrame:
    banks = [
        ("Bank A", 25, 30.0),
        ("Bank B", 20, 25.0),
        ("Bank C", 18, 18.0),
        ("Bank D", 15, 12.0),
        ("Bank E", 12, 8.0),
        ("Bank F", 10, 7.0),
    ]
    total_branches = sum(b[1] for b in banks)
    total_deposits = sum(b[2] for b in banks)
    rows = []
    for bank, branches, deposits in banks:
        rows.append(
            {
                "msa_name": "Fallback MSA",
                "year": 2024,
                "institution_name": bank,
                "branch_count": branches,
                "deposits": deposits,
                "total_branches": total_branches,
                "total_deposits": total_deposits,
            }
        )
    return pd.DataFrame(rows)


def test_branch_deficit_identity_holds():
    panel = _panel_single_year()
    out = compute_gap_analysis(panel, target_bank="Bank F", target_mode="beat_5th", margin_pct=0.25)
    row = out.iloc[0]

    assert row["branch_deficit"] == row["required_branch_count"] - row["current_branch_count"]


def test_proportional_fallback_recomputes_consistently():
    panel = _panel_single_year()
    out = compute_gap_analysis(panel, target_bank="Bank F", target_mode="beat_5th", margin_pct=0.25)
    row = out.iloc[0]

    assert row["required_branch_method"] == "proportional_fallback"

    expected_required_share = row["current_branch_share_pct"] * (row["target_deposit_share_pct"] / row["current_deposit_share_pct"])
    assert row["required_branch_share_pct"] == pytest.approx(expected_required_share, rel=1e-6)

    expected_required_count = math.ceil(expected_required_share / 100.0 * 100.0)
    assert row["required_branch_count"] == expected_required_count


def test_at_target_tolerance_sets_zero_deficit():
    panel = _panel_single_year()
    out = compute_gap_analysis(panel, target_bank="Bank E", target_mode="beat_5th", margin_pct=0.02)
    row = out.iloc[0]

    # Bank E current share = 8.00; target is 8.02 (within tolerance of 0.05pp)
    assert row["required_branch_method"] == "at_target_tolerance"
    assert row["branch_deficit"] == 0
    assert row["required_branch_count"] == row["current_branch_count"]
