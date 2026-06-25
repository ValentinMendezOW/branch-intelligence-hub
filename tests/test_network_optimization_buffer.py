"""Tests for top-5 buffer semantics in network optimization."""

import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from branch_hub.analysis.network_optimization import compute_gap_analysis


def _panel_one_msa() -> pd.DataFrame:
    rows = []
    yearly = {
        2023: [
            ("Bank A", 25, 30.0),
            ("Bank B", 20, 25.0),
            ("Bank C", 18, 18.0),
            ("Bank D", 15, 12.0),
            ("Bank E", 12, 8.0),
            ("Bank F", 10, 7.0),
        ],
        2024: [
            ("Bank A", 26, 30.5),
            ("Bank B", 20, 24.5),
            ("Bank C", 18, 18.0),
            ("Bank D", 14, 12.0),
            ("Bank E", 12, 8.0),
            ("Bank F", 10, 7.0),
        ],
    }
    for year, banks in yearly.items():
        total_branches = sum(b[1] for b in banks)
        total_deposits = sum(b[2] for b in banks)
        for bank, branches, deposits in banks:
            rows.append(
                {
                    "msa_name": "Test MSA",
                    "year": year,
                    "institution_name": bank,
                    "branch_count": branches,
                    "deposits": deposits,
                    "total_branches": total_branches,
                    "total_deposits": total_deposits,
                }
            )
    return pd.DataFrame(rows)


def test_top5_buffer_positive_when_above_cutoff():
    panel = _panel_one_msa()
    out = compute_gap_analysis(panel, target_bank="Bank A", target_mode="beat_5th", margin_pct=0.25)
    row = out.iloc[0]

    expected_fifth_share = 8.0
    expected_buffer = row["current_deposit_share_pct"] - expected_fifth_share

    assert row["top5_buffer_pp_current"] > 0
    assert row["top5_buffer_pp_current"] == pytest.approx(expected_buffer, abs=1e-6)


def test_top5_buffer_negative_when_below_cutoff():
    panel = _panel_one_msa()
    out = compute_gap_analysis(panel, target_bank="Bank F", target_mode="beat_5th", margin_pct=0.25)
    row = out.iloc[0]

    expected_fifth_share = 8.0
    expected_buffer = row["current_deposit_share_pct"] - expected_fifth_share

    assert row["top5_buffer_pp_current"] < 0
    assert row["top5_buffer_pp_current"] == pytest.approx(expected_buffer, abs=1e-6)
