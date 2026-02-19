"""De novo backtest with optional rolling as-of-year feature snapshots.

Methodology:
1. Identify historical de novo openings.
2. For each opening year, train (or reuse) a model with only data available up to that year.
3. Predict year-1 and year-2 deposits at opening coordinates.
4. Compare predictions to observed deposits from multi-year panel.
"""

from __future__ import annotations

import inspect
import logging
from typing import Optional

import numpy as np
import pandas as pd

from branch_hub.models.denovo import DeNovoModel
from branch_hub.collectors.fdic import detect_denovo_openings
from branch_hub.collectors.tract_demographics import TractDemographicsCollector
from branch_hub.utils.evaluation import mape, mae, bias, log_mape

logger = logging.getLogger(__name__)


def _supports_parameter(func, param_name: str) -> bool:
    try:
        return param_name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def run_denovo_backtest(
    branches_df: pd.DataFrame,
    sod_df: pd.DataFrame,
    multi_year_sod: pd.DataFrame,
    demographics_df: pd.DataFrame,
    target_bank: Optional[str] = None,
    min_opening_year: int = 2018,
    trade_area_radius: float = 3.0,
    max_first_year_deposits: Optional[float] = 25_000_000,
    demographic_mode: str = "static",
    tract_demographics_path: Optional[str] = None,
    rolling_backtest: bool = True,
    state_name: Optional[str] = None,
) -> dict:
    """Run de novo prediction backtest.

    demographic_mode:
      - "static": legacy behavior using currently loaded demographics snapshot.
      - "historical_county": use county-year historical demographics by opening year.
      - "historical_tract": county-year + tract-level features by opening year.
    """
    source_for_openings = multi_year_sod if not multi_year_sod.empty else sod_df
    denovos = detect_denovo_openings(
        source_for_openings,
        min_year=min_opening_year,
        max_first_year_deposits=max_first_year_deposits,
    )
    if target_bank:
        denovos = denovos[
            denovos["institution_name"].str.contains(target_bank, case=False, na=False)
        ]
    denovos = denovos.dropna(subset=["latitude", "longitude", "year_opened"])

    if denovos.empty:
        cap_note = (
            f" with first-year deposits <= ${max_first_year_deposits:,.0f}"
            if max_first_year_deposits
            else ""
        )
        return {
            "status": "no_denovos",
            "message": f"No de novo openings detected after {min_opening_year}{cap_note}",
        }

    effective_state = _resolve_state_name(state_name, branches_df, sod_df)
    temporal_provider = None
    use_tract_features = False
    if demographic_mode in {"historical_county", "historical_tract"}:
        temporal_provider = TractDemographicsCollector(tract_demographics_path)
        use_tract_features = demographic_mode == "historical_tract"

    # Cache one model per opening year to keep runtime bounded.
    model_cache: dict[int, tuple[DeNovoModel, dict]] = {}
    train_rows: list[dict] = []
    results = []

    for _, row in denovos.iterrows():
        try:
            as_of_year = int(pd.to_numeric(row.get("year_opened"), errors="coerce"))
            if as_of_year not in model_cache:
                train_sod = (
                    _build_asof_snapshot(multi_year_sod, as_of_year)
                    if rolling_backtest and not multi_year_sod.empty
                    else sod_df.copy()
                )
                if train_sod.empty:
                    train_sod = sod_df.copy()

                demo_snapshot = demographics_df
                if temporal_provider is not None and effective_state:
                    demo_snapshot = temporal_provider.get_state_county_demographics(effective_state, as_of_year)
                    if demo_snapshot.empty:
                        demo_snapshot = demographics_df

                model_kwargs = {
                    "branches_df": branches_df,
                    "sod_df": train_sod,
                    "demographics_df": demo_snapshot,
                    "target_bank": target_bank or "ALL",
                    "trade_area_radius": trade_area_radius,
                }
                if _supports_parameter(DeNovoModel.__init__, "temporal_demo_provider"):
                    model_kwargs["temporal_demo_provider"] = temporal_provider
                if _supports_parameter(DeNovoModel.__init__, "feature_year"):
                    model_kwargs["feature_year"] = as_of_year if temporal_provider is not None else None
                if _supports_parameter(DeNovoModel.__init__, "use_tract_features"):
                    model_kwargs["use_tract_features"] = use_tract_features
                if _supports_parameter(DeNovoModel.__init__, "state_name"):
                    model_kwargs["state_name"] = effective_state

                model = DeNovoModel(**model_kwargs)
                train_result = model.train()
                model_cache[as_of_year] = (model, train_result)
                train_rows.append(
                    {
                        "as_of_year": as_of_year,
                        "status": "error" if "error" in train_result else "ok",
                        "message": train_result.get("error", ""),
                        "n_train": int(train_result.get("n_train", 0)) if "error" not in train_result else 0,
                        "r2": float(train_result.get("r2", np.nan)) if "error" not in train_result else np.nan,
                    }
                )

            model, train_result = model_cache[as_of_year]
            if "error" in train_result:
                continue

            if temporal_provider is not None and _supports_parameter(model.forecast, "feature_year"):
                forecast = model.forecast(
                    row["latitude"],
                    row["longitude"],
                    feature_year=as_of_year,
                )
            else:
                forecast = model.forecast(
                    row["latitude"],
                    row["longitude"],
                )
            if "error" in forecast:
                continue

            actual_deposits = row.get("deposits", np.nan)
            age = row.get("branch_age_years", np.nan)
            predicted_yr1 = forecast["trajectory"].get(1, {}).get("p50", np.nan)
            predicted_yr2 = forecast["trajectory"].get(2, {}).get("p50", np.nan)
            predicted_yr5 = forecast["steady_state_yr5"]

            branch_id = row.get("office_number")
            actual_yr1 = _get_deposit_at_age(multi_year_sod, branch_id, 1)
            actual_yr2 = _get_deposit_at_age(multi_year_sod, branch_id, 2)

            results.append(
                {
                    "branch_name": row.get("branch_name", ""),
                    "institution_name": row.get("institution_name", ""),
                    "city": row.get("city", ""),
                    "county": row.get("county", ""),
                    "year_opened": row.get("year_opened"),
                    "as_of_year": as_of_year,
                    "current_age": age,
                    "actual_current_deposits": actual_deposits,
                    "predicted_yr1": predicted_yr1,
                    "actual_yr1": actual_yr1,
                    "predicted_yr2": predicted_yr2,
                    "actual_yr2": actual_yr2,
                    "predicted_yr5": predicted_yr5,
                    "feature_year_used": forecast.get("feature_year"),
                }
            )
        except Exception as exc:
            logger.warning("Backtest error for branch %s: %s", row.get("branch_name"), exc)

    if not results:
        return {"status": "no_predictions", "message": "Could not generate predictions for any de novo"}

    results_df = pd.DataFrame(results)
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

    train_result_df = pd.DataFrame(train_rows).drop_duplicates(subset=["as_of_year"]) if train_rows else pd.DataFrame()
    return {
        "status": "success",
        "n_denovos": len(denovos),
        "n_predicted": len(results_df),
        "metrics": metrics,
        "predictions": results_df,
        "train_result": train_result_df.sort_values("as_of_year") if not train_result_df.empty else pd.DataFrame(),
        "demographic_mode": demographic_mode,
        "rolling_backtest": rolling_backtest,
    }


def _resolve_state_name(state_name: Optional[str], branches_df: pd.DataFrame, sod_df: pd.DataFrame) -> str:
    if state_name:
        return str(state_name)
    if "state" in branches_df.columns and branches_df["state"].notna().any():
        return str(branches_df["state"].dropna().iloc[0])
    if "state_abbr" in branches_df.columns and branches_df["state_abbr"].notna().any():
        return str(branches_df["state_abbr"].dropna().iloc[0])
    if "state" in sod_df.columns and sod_df["state"].notna().any():
        return str(sod_df["state"].dropna().iloc[0])
    if "state_abbr" in sod_df.columns and sod_df["state_abbr"].notna().any():
        return str(sod_df["state_abbr"].dropna().iloc[0])
    return ""


def _build_asof_snapshot(multi_year_sod: pd.DataFrame, as_of_year: int) -> pd.DataFrame:
    """Build latest observed branch snapshot up to as_of_year."""
    if multi_year_sod.empty:
        return pd.DataFrame()
    if "year" not in multi_year_sod.columns:
        return multi_year_sod.copy()

    df = multi_year_sod.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[df["year"].notna() & (df["year"] <= int(as_of_year))]
    if df.empty:
        return pd.DataFrame()

    if "office_number" in df.columns:
        idx = df.sort_values("year").groupby("office_number")["year"].idxmax()
        snap = df.loc[idx].copy()
    else:
        snap = df.sort_values("year").copy()

    if "year_opened" in snap.columns:
        snap["year_opened"] = pd.to_numeric(snap["year_opened"], errors="coerce")
        snap["branch_age_years"] = int(as_of_year) - snap["year_opened"]
    return snap


def _get_deposit_at_age(multi_year: pd.DataFrame, branch_id, target_age: int) -> float:
    """Look up a branch's deposits at a specific age from multi-year SOD data."""
    if multi_year.empty or branch_id is None:
        return np.nan
    branch_data = multi_year[multi_year["office_number"] == branch_id]
    if branch_data.empty:
        return np.nan

    local = branch_data.copy()
    if "branch_age_years" not in local.columns and {"year", "year_opened"}.issubset(local.columns):
        local["branch_age_years"] = pd.to_numeric(local["year"], errors="coerce") - pd.to_numeric(local["year_opened"], errors="coerce")

    if "branch_age_years" in local.columns:
        closest = local.iloc[(local["branch_age_years"].fillna(999) - target_age).abs().argsort()[:1]]
        if not closest.empty and abs(float(closest["branch_age_years"].iloc[0]) - target_age) <= 1:
            return float(closest["deposits"].iloc[0])
    return np.nan
