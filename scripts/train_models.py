#!/usr/bin/env python3
"""Train all models for a given state/bank and save metrics."""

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
from branch_hub.models.greenfield import GreenfieldModel
from branch_hub.models.denovo import DeNovoModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train greenfield and de novo models")
    parser.add_argument("--state", default="New Jersey")
    parser.add_argument("--bank", default="JPMorgan Chase Bank")
    args = parser.parse_args()

    state_fips = STATE_FIPS.get(args.state)
    branches = FDICCollector().get_state_branches(args.state)
    sod = apply_sod_filters(FDICSODCollector().get_state_sod(args.state))
    demographics = CensusCollector(CENSUS_API_KEY).get_county_demographics(state_fips)

    results = {}

    # Greenfield
    logger.info("Training Greenfield model...")
    gf = GreenfieldModel(branches, sod, demographics, args.bank)
    results["greenfield"] = gf.train()

    # De Novo
    logger.info("Training De Novo model...")
    dn = DeNovoModel(branches, sod, demographics, args.bank)
    results["denovo"] = dn.train()

    # Save results
    out_path = CACHE_DIR / f"train_results_{args.state.replace(' ', '_').lower()}.json"

    # Convert non-serializable values
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, (float, int, str, bool, type(None))):
            return obj
        return str(obj)

    with open(out_path, "w") as f:
        json.dump(clean(results), f, indent=2)
    logger.info("Results saved to %s", out_path)
    print(json.dumps(clean(results), indent=2))


if __name__ == "__main__":
    main()
