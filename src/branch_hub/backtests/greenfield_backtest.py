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
from datetime import date, datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from branch_hub.geo.distance import haversine_vectorized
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
    *,
    as_of_date: Optional[date] = None,
) -> dict:
    """Run greenfield backtest.

    An explicit cutoff is used exactly; lookback_years remains the CLI default.
    Returns dict with metrics, recommended sites, actual openings, and matches.
    """
    if as_of_date is None:
        as_of_date = datetime.now() - timedelta(days=lookback_years * 365)
    else:
        as_of_date = pd.Timestamp(as_of_date).normalize().to_pydatetime()
        if as_of_date.date() >= date.today():
            raise ValueError("Backtest cutoff must be before today.")
        lookback_years = (date.today() - as_of_date.date()).days / 365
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
    reference_for_county = branches_before if not branches_before.empty else all_branches_df
    scored = _attach_county_estimate(scored, reference_for_county)
    actual_openings = _attach_county_estimate(actual_openings, reference_for_county)
    top_recs = scored.head(top_n)

    # Match recommendations against actual openings (point-level)
    rec_latlons = top_recs[["latitude", "longitude"]].values
    act_latlons = actual_openings[["latitude", "longitude"]].values

    point_metrics = hit_rate_at_n(rec_latlons, act_latlons, match_radius_miles, top_n)

    # Random baseline for point-level metric
    if len(candidates) > top_n:
        random_trials = []
        for _ in range(100):
            sample = candidates.sample(top_n)
            r_latlons = sample[["latitude", "longitude"]].values
            r_metrics = hit_rate_at_n(r_latlons, act_latlons, match_radius_miles, top_n)
            random_trials.append(r_metrics["hit_rate"])
        point_metrics["random_baseline_hit_rate"] = float(np.mean(random_trials))
        point_metrics["lift_vs_random"] = (
            point_metrics["hit_rate"] / point_metrics["random_baseline_hit_rate"]
            if point_metrics["random_baseline_hit_rate"] > 0 else float("inf")
        )
    else:
        point_metrics["random_baseline_hit_rate"] = np.nan
        point_metrics["lift_vs_random"] = np.nan

    # County-level metrics (default display mode)
    county_metrics = _county_hit_rate_at_n(top_recs, actual_openings, top_n)

    if len(scored) > top_n:
        county_random_trials = []
        for _ in range(100):
            sample = scored.sample(top_n)
            county_random_trials.append(
                float(sample["county_clean"].isin(set(actual_openings["county_clean"].dropna())).mean())
            )
        county_metrics["random_baseline_hit_rate"] = float(np.mean(county_random_trials))
        county_metrics["lift_vs_random"] = (
            county_metrics["hit_rate"] / county_metrics["random_baseline_hit_rate"]
            if county_metrics["random_baseline_hit_rate"] > 0 else float("inf")
        )
    else:
        county_metrics["random_baseline_hit_rate"] = np.nan
        county_metrics["lift_vs_random"] = np.nan

    display_metrics = county_metrics if county_metrics["n_recommended"] > 0 else point_metrics

    return {
        "status": "success",
        "as_of_date": as_of_date.strftime("%Y-%m-%d"),
        "lookback_years": lookback_years,
        "n_actual": len(actual_openings),
        "n_recommended": top_n,
        "metrics": display_metrics,
        "metrics_point": point_metrics,
        "metrics_county": county_metrics,
        "metric_level": "county",
        "recommendations": top_recs,
        "actual_openings": actual_openings,
        "train_result": train_result,
    }


def _normalize_county_series(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(" County", "", regex=False)
        .str.split(",")
        .str[0]
        .str.strip()
        .str.upper()
    )
    return cleaned.replace({"": np.nan, "NAN": np.nan, "NONE": np.nan})


def _attach_county_estimate(points_df: pd.DataFrame, reference_df: pd.DataFrame) -> pd.DataFrame:
    """Attach county_clean to points, falling back to nearest known branch county."""
    out = points_df.copy()
    out["county_clean"] = np.nan
    if out.empty:
        return out

    if "county" in out.columns:
        out["county_clean"] = _normalize_county_series(out["county"])

    missing = out["county_clean"].isna()
    if not missing.any():
        return out

    ref = reference_df.dropna(subset=["latitude", "longitude", "county"]).copy()
    if ref.empty:
        return out

    ref["county_clean"] = _normalize_county_series(ref["county"])
    ref = ref.dropna(subset=["county_clean"])
    if ref.empty:
        return out

    ref_lat = ref["latitude"].to_numpy()
    ref_lon = ref["longitude"].to_numpy()
    ref_county = ref["county_clean"].to_numpy()

    for idx, row in out.loc[missing, ["latitude", "longitude"]].iterrows():
        dists = haversine_vectorized(row["latitude"], row["longitude"], ref_lat, ref_lon)
        out.at[idx, "county_clean"] = ref_county[int(np.argmin(dists))]

    return out


def _county_hit_rate_at_n(
    recommended_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    n: Optional[int] = None,
) -> dict:
    """County-level matching: hit if recommendation county matches any actual opening county."""
    rec = recommended_df.head(n).copy() if n is not None else recommended_df.copy()
    act = actual_df.copy()

    if rec.empty or act.empty:
        return {
            "hit_rate": 0.0,
            "recall": 0.0,
            "hits": 0,
            "n_recommended": int(len(rec)),
            "n_actual": int(len(act)),
            "mean_distance_to_hit": np.nan,
            "matched_counties": 0,
            "n_recommended_counties": 0,
            "n_actual_counties": 0,
        }

    rec["county_clean"] = _normalize_county_series(rec.get("county_clean", pd.Series(index=rec.index)))
    act["county_clean"] = _normalize_county_series(act.get("county_clean", pd.Series(index=act.index)))

    actual_counties = set(act["county_clean"].dropna().tolist())
    rec_hit_mask = rec["county_clean"].isin(actual_counties)

    rec_unique = set(rec["county_clean"].dropna().tolist())
    matched_counties = rec_unique & actual_counties

    distances_to_hit: list[float] = []
    act_geo = act.dropna(subset=["latitude", "longitude", "county_clean"])
    for _, rec_row in rec.loc[rec_hit_mask].iterrows():
        county_act = act_geo[act_geo["county_clean"] == rec_row["county_clean"]]
        if county_act.empty:
            continue
        dists = haversine_vectorized(
            rec_row["latitude"],
            rec_row["longitude"],
            county_act["latitude"].to_numpy(),
            county_act["longitude"].to_numpy(),
        )
        distances_to_hit.append(float(np.min(dists)))

    return {
        "hit_rate": float(rec_hit_mask.mean()) if len(rec) else 0.0,
        "recall": float(len(matched_counties) / len(actual_counties)) if actual_counties else 0.0,
        "hits": int(rec_hit_mask.sum()),
        "n_recommended": int(len(rec)),
        "n_actual": int(len(act)),
        "mean_distance_to_hit": float(np.mean(distances_to_hit)) if distances_to_hit else np.nan,
        "matched_counties": int(len(matched_counties)),
        "n_recommended_counties": int(len(rec_unique)),
        "n_actual_counties": int(len(actual_counties)),
    }
