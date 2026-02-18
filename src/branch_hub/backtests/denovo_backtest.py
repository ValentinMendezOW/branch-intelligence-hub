"""De novo backtest: predict deposits for historical de novo openings
and compare against actual outcomes.

Methodology:
1. Identify historical de novo openings.
2. For each, freeze features as of opening date.
3. Predict year-1 and year-2 deposits.
4. Compare against actual.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from branch_hub.models.denovo import DeNovoModel
from branch_hub.collectors.fdic import detect_denovo_openings
from branch_hub.utils.evaluation import mape, mae, bias, log_mape

logger = logging.getLogger(__name__)


def run_denovo_backtest(
    branches_df: pd.DataFrame,
    sod_df: pd.DataFrame,
    multi_year_sod: pd.DataFrame,
    demographics_df: pd.DataFrame,
    target_bank: Optional[str] = None,
    min_opening_year: int = 2018,
    trade_area_radius: float = 3.0,
) -> dict:
    """Run de novo deposit prediction backtest.

    Returns dict with per-branch predictions, actual deposits, and aggregate metrics.
    """
    # Detect de novo openings
    denovos = detect_denovo_openings(sod_df, min_year=min_opening_year)
    if target_bank:
        denovos = denovos[
            denovos["institution_name"].str.contains(target_bank, case=False, na=False)
        ]
    denovos = denovos.dropna(subset=["latitude", "longitude"])

    if denovos.empty:
        return {
            "status": "no_denovos",
            "message": f"No de novo openings detected after {min_opening_year}",
        }

    # Train model on all data (steady-state model uses mature branches)
    model = DeNovoModel(
        branches_df, sod_df, demographics_df,
        target_bank or "ALL", trade_area_radius,
    )
    train_result = model.train()
    if "error" in train_result:
        return {"status": "train_error", "message": train_result["error"]}

    # For each de novo opening, predict and compare
    results = []
    for _, row in denovos.iterrows():
        try:
            forecast = model.forecast(row["latitude"], row["longitude"])
            if "error" in forecast:
                continue

            actual_deposits = row.get("deposits", np.nan)
            age = row.get("branch_age_years", np.nan)

            predicted_yr1 = forecast["trajectory"].get(1, {}).get("p50", np.nan)
            predicted_yr2 = forecast["trajectory"].get(2, {}).get("p50", np.nan)
            predicted_yr5 = forecast["steady_state_yr5"]

            # Try to get actual deposits at different ages from multi-year data
            branch_id = row.get("office_number")
            actual_yr1 = _get_deposit_at_age(multi_year_sod, branch_id, 1)
            actual_yr2 = _get_deposit_at_age(multi_year_sod, branch_id, 2)

            results.append({
                "branch_name": row.get("branch_name", ""),
                "institution_name": row.get("institution_name", ""),
                "city": row.get("city", ""),
                "county": row.get("county", ""),
                "year_opened": row.get("year_opened"),
                "current_age": age,
                "actual_current_deposits": actual_deposits,
                "predicted_yr1": predicted_yr1,
                "actual_yr1": actual_yr1,
                "predicted_yr2": predicted_yr2,
                "actual_yr2": actual_yr2,
                "predicted_yr5": predicted_yr5,
            })
        except Exception as e:
            logger.warning("Backtest error for branch %s: %s", row.get("branch_name"), e)

    if not results:
        return {"status": "no_predictions", "message": "Could not generate predictions for any de novo"}

    results_df = pd.DataFrame(results)

    # Compute aggregate metrics
    metrics = {}
    for yr_label, pred_col, actual_col in [
        ("yr1", "predicted_yr1", "actual_yr1"),
        ("yr2", "predicted_yr2", "actual_yr2"),
    ]:
        mask = results_df[pred_col].notna() & results_df[actual_col].notna() & (results_df[actual_col] > 0)
        if mask.sum() >= 3:
            actual = results_df.loc[mask, actual_col].values
            predicted = results_df.loc[mask, pred_col].values
            metrics[f"mape_{yr_label}"] = mape(actual, predicted)
            metrics[f"mae_{yr_label}"] = mae(actual, predicted)
            metrics[f"log_mape_{yr_label}"] = log_mape(actual, predicted)
            metrics[f"bias_{yr_label}"] = bias(actual, predicted)
            metrics[f"n_{yr_label}"] = int(mask.sum())

    return {
        "status": "success",
        "n_denovos": len(denovos),
        "n_predicted": len(results_df),
        "metrics": metrics,
        "predictions": results_df,
        "train_result": train_result,
    }


def _get_deposit_at_age(multi_year: pd.DataFrame, branch_id, target_age: int) -> float:
    """Look up a branch's deposits at a specific age from multi-year SOD data."""
    if multi_year.empty or branch_id is None:
        return np.nan
    branch_data = multi_year[multi_year["office_number"] == branch_id]
    if branch_data.empty:
        return np.nan
    if "branch_age_years" in branch_data.columns:
        closest = branch_data.iloc[
            (branch_data["branch_age_years"].fillna(999) - target_age).abs().argsort()[:1]
        ]
        if not closest.empty and abs(closest["branch_age_years"].iloc[0] - target_age) <= 1:
            return float(closest["deposits"].iloc[0])
    return np.nan
