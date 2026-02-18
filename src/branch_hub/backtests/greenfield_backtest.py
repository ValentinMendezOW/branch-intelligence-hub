"""Greenfield backtest: "If we ran this model N years ago, which recommended
locations did the target bank actually open?"

Methodology:
1. Set as-of date = today - N years.
2. Filter data to only include branches existing before as-of date.
3. Run greenfield model to generate top-N recommendations.
4. Compare against actual openings after as-of date.
5. Compute hit-rate, recall, mean distance to nearest hit.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from branch_hub.models.greenfield import GreenfieldModel
from branch_hub.utils.evaluation import hit_rate_at_n

logger = logging.getLogger(__name__)


def run_greenfield_backtest(
    all_branches_df: pd.DataFrame,
    sod_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    target_bank: str,
    lookback_years: int = 2,
    top_n: int = 20,
    match_radius_miles: float = 3.0,
    trade_area_radius: float = 3.0,
) -> dict:
    """Run greenfield backtest.

    Returns dict with metrics, recommended sites, actual openings, and matches.
    """
    as_of_date = datetime.now() - timedelta(days=lookback_years * 365)
    as_of_year = as_of_date.year

    logger.info(
        "Running greenfield backtest for %s, as-of %s, top-%d",
        target_bank, as_of_date.strftime("%Y-%m-%d"), top_n,
    )

    # Split data: training (before as-of) and actual (after as-of)
    branches_before = all_branches_df[
        all_branches_df["established_date"].notna()
        & (all_branches_df["established_date"] < as_of_date)
    ].copy()

    sod_before = sod_df.copy()
    if "year_opened" in sod_df.columns:
        sod_before = sod_df[sod_df["year_opened"].fillna(0) < as_of_year].copy()

    # Actual new openings by target bank after as-of date
    actual_openings = all_branches_df[
        all_branches_df["institution_name"].str.contains(target_bank, case=False, na=False)
        & all_branches_df["established_date"].notna()
        & (all_branches_df["established_date"] >= as_of_date)
    ].dropna(subset=["latitude", "longitude"]).copy()

    if actual_openings.empty:
        return {
            "status": "no_actual_openings",
            "message": f"No new {target_bank} openings found after {as_of_date.strftime('%Y-%m-%d')}",
            "n_actual": 0,
            "recommendations": pd.DataFrame(),
        }

    # Train model on pre-as-of data
    model = GreenfieldModel(
        branches_before, sod_before, demographics_df,
        target_bank, trade_area_radius,
    )
    train_result = model.train()
    if "error" in train_result:
        return {"status": "train_error", "message": train_result["error"]}

    # Generate candidates in the bounding box of actual openings (with buffer)
    buffer = 0.5  # ~35 miles
    lat_min = actual_openings["latitude"].min() - buffer
    lat_max = actual_openings["latitude"].max() + buffer
    lon_min = actual_openings["longitude"].min() - buffer
    lon_max = actual_openings["longitude"].max() + buffer

    candidates = model.generate_candidates(
        lat_min, lat_max, lon_min, lon_max,
        min_population=5000, min_distance_own=0.5, max_candidates=300,
    )
    if candidates.empty:
        return {"status": "no_candidates", "message": "No viable candidates generated"}

    scored = model.score_candidates(candidates)
    top_recs = scored.head(top_n)

    # Match recommendations against actual openings
    rec_latlons = top_recs[["latitude", "longitude"]].values
    act_latlons = actual_openings[["latitude", "longitude"]].values

    metrics = hit_rate_at_n(rec_latlons, act_latlons, match_radius_miles, top_n)

    # Random baseline: what hit rate would random selection achieve?
    if len(candidates) > top_n:
        random_trials = []
        for _ in range(100):
            sample = candidates.sample(top_n)
            r_latlons = sample[["latitude", "longitude"]].values
            r_metrics = hit_rate_at_n(r_latlons, act_latlons, match_radius_miles, top_n)
            random_trials.append(r_metrics["hit_rate"])
        metrics["random_baseline_hit_rate"] = float(np.mean(random_trials))
        metrics["lift_vs_random"] = (
            metrics["hit_rate"] / metrics["random_baseline_hit_rate"]
            if metrics["random_baseline_hit_rate"] > 0 else float("inf")
        )
    else:
        metrics["random_baseline_hit_rate"] = np.nan
        metrics["lift_vs_random"] = np.nan

    return {
        "status": "success",
        "as_of_date": as_of_date.strftime("%Y-%m-%d"),
        "lookback_years": lookback_years,
        "n_actual": len(actual_openings),
        "n_recommended": top_n,
        "metrics": metrics,
        "recommendations": top_recs,
        "actual_openings": actual_openings,
        "train_result": train_result,
    }
