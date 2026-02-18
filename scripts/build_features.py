#!/usr/bin/env python3
"""Build feature datasets for model training. Outputs parquet files to data/cache."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
import logging
from branch_hub.utils.config import CENSUS_API_KEY, BEA_API_KEY, STATE_FIPS, CACHE_DIR
from branch_hub.collectors.fdic import FDICCollector, FDICSODCollector, apply_sod_filters
from branch_hub.collectors.census import CensusCollector
from branch_hub.features.feature_builder import build_branch_features, compute_county_competition

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build feature dataset for a state")
    parser.add_argument("--state", default="New Jersey")
    parser.add_argument("--bank", default="JPMorgan Chase Bank")
    args = parser.parse_args()

    state_fips = STATE_FIPS.get(args.state)
    if not state_fips:
        logger.error("Unknown state: %s", args.state)
        return

    logger.info("Building features for %s", args.state)

    branches = FDICCollector().get_state_branches(args.state)
    sod = apply_sod_filters(FDICSODCollector().get_state_sod(args.state))
    demographics = CensusCollector(CENSUS_API_KEY).get_county_demographics(state_fips)

    # Branch-level features
    features = build_branch_features(branches, demographics, args.bank, 3.0)
    out_path = CACHE_DIR / f"features_{args.state.replace(' ', '_').lower()}.parquet"
    features.to_parquet(out_path, index=False)
    logger.info("Saved %d branch features to %s", len(features), out_path)

    # County competition
    comp = compute_county_competition(sod)
    comp_path = CACHE_DIR / f"competition_{args.state.replace(' ', '_').lower()}.parquet"
    comp.to_parquet(comp_path, index=False)
    logger.info("Saved county competition to %s", comp_path)


if __name__ == "__main__":
    main()
