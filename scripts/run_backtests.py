#!/usr/bin/env python3
"""Run greenfield and de novo backtests and print results."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
import json
import logging
from branch_hub.utils.config import CENSUS_API_KEY, STATE_FIPS, CACHE_DIR
from branch_hub.collectors.fdic import FDICCollector, FDICSODCollector, apply_sod_filters
from branch_hub.collectors.census import CensusCollector
from branch_hub.backtests.greenfield_backtest import run_greenfield_backtest
from branch_hub.backtests.denovo_backtest import run_denovo_backtest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run backtests")
    parser.add_argument("--state", default="New Jersey")
    parser.add_argument("--bank", default="JPMorgan Chase Bank")
    parser.add_argument("--lookback", type=int, default=2, help="Years to look back")
    args = parser.parse_args()

    state_fips = STATE_FIPS.get(args.state)
    branches = FDICCollector().get_state_branches(args.state)
    sod = apply_sod_filters(FDICSODCollector().get_state_sod(args.state))
    demographics = CensusCollector(CENSUS_API_KEY).get_county_demographics(state_fips)

    # Greenfield backtest
    logger.info("Running Greenfield backtest...")
    gf_bt = run_greenfield_backtest(
        branches, sod, demographics, args.bank,
        lookback_years=args.lookback, top_n=20,
    )
    print("\n=== GREENFIELD BACKTEST ===")
    print(f"Status: {gf_bt['status']}")
    if gf_bt["status"] == "success":
        m = gf_bt["metrics"]
        print(f"Hit Rate: {m['hit_rate']:.1%}")
        print(f"Recall: {m['recall']:.1%}")
        print(f"Lift vs Random: {m.get('lift_vs_random', 'N/A')}")
        print(f"Actual Openings: {gf_bt['n_actual']}")
    else:
        print(f"Message: {gf_bt.get('message', '')}")

    # De novo backtest
    logger.info("Running De Novo backtest...")
    multi_year = FDICSODCollector().get_multi_year_sod(args.state)
    dn_bt = run_denovo_backtest(
        branches, sod, multi_year, demographics,
        target_bank=args.bank,
    )
    print("\n=== DE NOVO BACKTEST ===")
    print(f"Status: {dn_bt['status']}")
    if dn_bt["status"] == "success":
        for k, v in dn_bt["metrics"].items():
            print(f"  {k}: {v}")
    else:
        print(f"Message: {dn_bt.get('message', '')}")


if __name__ == "__main__":
    main()
