"""De Novo Branch Financial Forecasting: address -> 5-year deposit trajectory.

Two-stage framework:
  (a) Steady-state model: predict year-5 deposits from site/trade-area features.
  (b) Ramp-up curve: fraction of steady-state by branch age, conditioned on market type.

Bank-specific calibration: shift predictions using the target bank's historical
residual in similar market segments.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from branch_hub.geo.distance import haversine_vectorized
from branch_hub.features.feature_builder import build_candidate_features
from branch_hub.optimizers.huff import estimate_cannibalization
from branch_hub.collectors.fdic import detect_denovo_openings
from branch_hub.collectors.tract_demographics import TractDemographicsCollector

logger = logging.getLogger(__name__)

# Default ramp-up curve: fraction of steady-state by year
# Derived from typical community bank ramp patterns
DEFAULT_RAMP = {1: 0.25, 2: 0.45, 3: 0.65, 4: 0.82, 5: 1.0}

FEATURE_COLS = [
    "ta_population", "ta_households", "ta_median_income",
    "ta_competitor_count", "ta_total_branches", "ta_hhi",
    "ta_dist_weighted_intensity", "ta_total_deposits",
]

TEMPORAL_FEATURE_COLS = [
    "hist_county_population",
    "hist_county_median_income",
    "hist_county_avg_household_income",
    "hist_county_population_growth_1y",
    "hist_county_population_growth_3y",
    "hist_county_median_income_growth_1y",
    "hist_county_median_income_growth_3y",
    "hist_tract_population",
    "hist_tract_median_income",
    "hist_tract_avg_household_income",
]


class DeNovoModel:

    def __init__(
        self,
        branches_df: pd.DataFrame,
        sod_df: pd.DataFrame,
        demographics_df: pd.DataFrame,
        target_bank: str,
        trade_area_radius: float = 3.0,
        temporal_demo_provider: Optional[TractDemographicsCollector] = None,
        feature_year: Optional[int] = None,
        use_tract_features: bool = False,
        state_name: Optional[str] = None,
    ):
        self.branches_df = branches_df
        self.sod_df = sod_df
        self.demographics_df = demographics_df
        self.target_bank = target_bank
        self.ta_radius = trade_area_radius
        self.temporal_demo_provider = temporal_demo_provider
        self.feature_year = int(feature_year) if feature_year is not None else None
        self.use_tract_features = bool(use_tract_features)
        self.state_name = state_name or self._infer_state_name()
        self.steady_state_model: Optional[GradientBoostingRegressor] = None
        self.ramp_curve: dict = DEFAULT_RAMP.copy()
        self._feature_names: list[str] = []
        self._residual_std: float = 0.0
        self._target_bank_deposit_stats: dict = {}

    def _infer_state_name(self) -> str:
        if "state" in self.branches_df.columns and self.branches_df["state"].notna().any():
            return str(self.branches_df["state"].dropna().iloc[0])
        if "state_abbr" in self.branches_df.columns and self.branches_df["state_abbr"].notna().any():
            return str(self.branches_df["state_abbr"].dropna().iloc[0])
        if "state" in self.sod_df.columns and self.sod_df["state"].notna().any():
            return str(self.sod_df["state"].dropna().iloc[0])
        if "state_abbr" in self.sod_df.columns and self.sod_df["state_abbr"].notna().any():
            return str(self.sod_df["state_abbr"].dropna().iloc[0])
        return ""

    def _attach_temporal_features(self, feat_df: pd.DataFrame, year: Optional[int]) -> pd.DataFrame:
        """Add historical/projected county+tract demographics for the selected feature year."""
        if feat_df.empty:
            return feat_df
        if self.temporal_demo_provider is None:
            return feat_df
        if year is None:
            return feat_df

        out = feat_df.copy()
        try:
            county_demo = self.temporal_demo_provider.get_state_county_demographics(self.state_name, int(year))
        except Exception as exc:
            logger.warning("Temporal county demographics unavailable for %s/%s: %s", self.state_name, year, exc)
            county_demo = pd.DataFrame()

        if not county_demo.empty:
            county_cols = [
                "county_fips",
                "county_clean",
                "population",
                "median_income",
                "avg_household_income",
                "population_growth_1y",
                "population_growth_3y",
                "median_household_income_growth_1y",
                "median_household_income_growth_3y",
            ]
            county_cols = [c for c in county_cols if c in county_demo.columns]
            county_demo = county_demo[county_cols].copy()

            if "county_fips" not in out.columns:
                out["county_fips"] = ""

            if "county" in out.columns:
                out["county_clean"] = out["county"].astype(str).str.replace(" County", "", regex=False).str.strip().str.upper()
                if "county_clean" in county_demo.columns:
                    out = out.merge(
                        county_demo.drop(columns=[c for c in ["county_fips"] if c in county_demo.columns]),
                        on="county_clean",
                        how="left",
                        suffixes=("", "_hist"),
                    )
            else:
                out = self.temporal_demo_provider.assign_points_to_census(out, lat_col="latitude", lon_col="longitude")
                if "county_fips" in county_demo.columns:
                    out = out.merge(county_demo, on="county_fips", how="left", suffixes=("", "_hist"))

            rename_map = {
                "population": "hist_county_population",
                "median_income": "hist_county_median_income",
                "avg_household_income": "hist_county_avg_household_income",
                "population_growth_1y": "hist_county_population_growth_1y",
                "population_growth_3y": "hist_county_population_growth_3y",
                "median_household_income_growth_1y": "hist_county_median_income_growth_1y",
                "median_household_income_growth_3y": "hist_county_median_income_growth_3y",
            }
            for src, dst in rename_map.items():
                if src in out.columns and dst not in out.columns:
                    out = out.rename(columns={src: dst})

        if self.use_tract_features:
            try:
                tract_demo = self.temporal_demo_provider.get_state_tract_year(self.state_name, int(year))
            except Exception as exc:
                logger.warning("Temporal tract demographics unavailable for %s/%s: %s", self.state_name, year, exc)
                tract_demo = pd.DataFrame()

            if not tract_demo.empty:
                if "tract_fips" not in out.columns:
                    out = self.temporal_demo_provider.assign_points_to_census(out, lat_col="latitude", lon_col="longitude")

                tract_cols = [c for c in ["tract_fips", "population", "median_household_income", "avg_household_income"] if c in tract_demo.columns]
                tract_demo = tract_demo[tract_cols].copy()
                out = out.merge(tract_demo, on="tract_fips", how="left", suffixes=("", "_tract"))

                tract_rename = {
                    "population": "hist_tract_population",
                    "median_household_income": "hist_tract_median_income",
                    "avg_household_income": "hist_tract_avg_household_income",
                }
                for src, dst in tract_rename.items():
                    if src in out.columns and dst not in out.columns:
                        out = out.rename(columns={src: dst})

        return out

    def train(self) -> dict:
        """Train steady-state deposit model on mature branches (age > 5 years)."""
        df = self.sod_df.dropna(subset=["latitude", "longitude"]).copy()
        if df.empty or "deposits" not in df.columns:
            return {"error": "No SOD data available"}

        # Use mature branches as steady-state training targets
        mature = df[(df["branch_age_years"].fillna(0) >= 5) & (df["deposits"] > 0)]
        if len(mature) < 30:
            mature = df[df["deposits"] > 0]

        candidates = mature[["latitude", "longitude"]].copy().reset_index(drop=True)
        if "county" in mature.columns:
            candidates["county"] = mature["county"].astype(str).values[:len(candidates)]
        if "county_fips" in mature.columns:
            candidates["county_fips"] = mature["county_fips"].astype(str).values[:len(candidates)]
        candidates["candidate_id"] = range(len(candidates))
        feat = build_candidate_features(
            candidates, self.branches_df, self.demographics_df,
            self.target_bank, self.ta_radius,
        )
        if "county" in candidates.columns and "county" not in feat.columns:
            feat = feat.merge(candidates[["candidate_id", "county"]], on="candidate_id", how="left")
        if "county_fips" in candidates.columns and "county_fips" not in feat.columns:
            feat = feat.merge(candidates[["candidate_id", "county_fips"]], on="candidate_id", how="left")

        if self.temporal_demo_provider is not None and self.feature_year is not None:
            feat = self._attach_temporal_features(feat, self.feature_year)

        feat["deposits"] = mature["deposits"].values[:len(feat)]

        available = [c for c in FEATURE_COLS if c in feat.columns]
        available += [c for c in TEMPORAL_FEATURE_COLS if c in feat.columns]
        available = list(dict.fromkeys(available))
        if not available:
            return {"error": "No usable features for de novo model training"}
        mask = feat["deposits"].notna() & (feat["deposits"] > 0)
        train = feat[mask].copy()

        if len(train) < 20:
            return {"error": f"Only {len(train)} training rows"}

        X = train[available].apply(pd.to_numeric, errors="coerce").fillna(0).values
        y = np.log1p(train["deposits"].values)

        self.steady_state_model = GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42,
        )
        self.steady_state_model.fit(X, y)
        self._feature_names = available
        self._residual_std = float(np.std(y - self.steady_state_model.predict(X)))
        self._target_bank_deposit_stats = self._compute_target_bank_stats()

        r2 = self.steady_state_model.score(X, y)
        importances = dict(zip(available, self.steady_state_model.feature_importances_))

        # Try to calibrate ramp curve from actual de novo data
        self._calibrate_ramp()

        return {
            "r2": r2,
            "n_train": len(train),
            "importances": importances,
            "target_bank_stats": self._target_bank_deposit_stats,
        }

    def _calibrate_ramp(self):
        """Attempt to calibrate ramp-up curve from detected de novo openings."""
        denovos = detect_denovo_openings(self.sod_df, min_year=2015)
        if denovos.empty or "branch_age_years" not in denovos.columns:
            return

        mature_median = self.sod_df[
            self.sod_df["branch_age_years"].fillna(0) >= 5
        ]["deposits"].median()
        if pd.isna(mature_median) or mature_median <= 0:
            return

        calibrated = {}
        for yr in range(1, 6):
            age_branches = denovos[
                (denovos["branch_age_years"] >= yr - 0.5)
                & (denovos["branch_age_years"] < yr + 0.5)
            ]
            if len(age_branches) >= 3:
                frac = age_branches["deposits"].median() / mature_median
                calibrated[yr] = np.clip(frac, 0.05, 1.2)

        # Only apply if monotonically non-decreasing; otherwise keep defaults
        vals = [calibrated.get(yr, self.ramp_curve[yr]) for yr in range(1, 6)]
        if all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)):
            for yr, frac in calibrated.items():
                self.ramp_curve[yr] = frac
        else:
            logger.info("Calibrated ramp non-monotonic; keeping defaults")

    def forecast(
        self,
        latitude: float,
        longitude: float,
        years: list[int] = [1, 2, 3, 4, 5],
        feature_year: Optional[int] = None,
    ) -> dict:
        """Predict deposit trajectory for a proposed new branch.

        Returns dict with p50, p10, p90 for each year, top drivers, comparables.
        """
        if self.steady_state_model is None:
            raise RuntimeError("Model not trained")

        # Build features for the proposed site
        cand = pd.DataFrame([{
            "latitude": latitude, "longitude": longitude, "candidate_id": 0,
        }])
        feat = build_candidate_features(
            cand, self.branches_df, self.demographics_df,
            self.target_bank, self.ta_radius,
        )
        eff_year = int(feature_year) if feature_year is not None else self.feature_year
        if self.temporal_demo_provider is not None and eff_year is not None:
            feat = self._attach_temporal_features(feat, eff_year)
        available = [c for c in self._feature_names if c in feat.columns]
        if not available:
            return {"error": "Cannot compute features for this location"}

        X = feat[available].fillna(0).values
        log_pred = self.steady_state_model.predict(X)[0]
        raw_steady_state = float(np.expm1(log_pred))
        steady_state_p50, calibration = self._apply_bank_context(raw_steady_state)

        # Uncertainty bands
        p10_factor = np.exp(-1.28 * self._residual_std)
        p90_factor = np.exp(1.28 * self._residual_std)

        trajectory = {}
        for yr in years:
            ramp = self.ramp_curve.get(yr, min(yr * 0.2, 1.0))
            p50 = steady_state_p50 * ramp
            trajectory[yr] = {
                "p50": p50,
                "p10": steady_state_p50 * ramp * p10_factor,
                "p90": steady_state_p50 * ramp * p90_factor,
            }

        # Cannibalization
        own = self.branches_df[
            self.branches_df["institution_name"].str.contains(self.target_bank, case=False, na=False)
        ].dropna(subset=["latitude", "longitude"])
        own_deposits = own["deposits"].fillna(0).values if "deposits" in own.columns else np.zeros(len(own))

        cannibalization = {"gross_deposits": steady_state_p50, "cannibalized": 0, "net_incremental": steady_state_p50}
        if not own.empty:
            cannibalization = estimate_cannibalization(
                latitude, longitude,
                own["latitude"].values, own["longitude"].values,
                own_deposits, steady_state_p50,
            )

        # Top drivers
        importances = dict(zip(self._feature_names, self.steady_state_model.feature_importances_))
        top_drivers = sorted(importances.items(), key=lambda x: -x[1])[:5]

        # Comparable branches (nearest mature branches with similar features)
        comparables = self._find_comparables(latitude, longitude, n=5)

        feature_values = {
            feat_name: float(feat.iloc[0][feat_name]) if pd.notna(feat.iloc[0][feat_name]) else np.nan
            for feat_name in available
        }

        return {
            "steady_state_yr5": steady_state_p50,
            "raw_steady_state_yr5": raw_steady_state,
            "trajectory": trajectory,
            "cannibalization": cannibalization,
            "top_drivers": top_drivers,
            "comparables": comparables,
            "feature_values": feature_values,
            "target_bank_stats": self._target_bank_deposit_stats,
            "calibration": calibration,
            "feature_year": eff_year,
        }

    def _find_comparables(self, lat: float, lon: float, n: int = 5) -> pd.DataFrame:
        """Find n nearest mature branches as comparables."""
        mature_all = self.sod_df[
            (self.sod_df["branch_age_years"].fillna(0) >= 3)
            & self.sod_df["latitude"].notna()
            & self.sod_df["longitude"].notna()
        ].copy()
        if mature_all.empty:
            return pd.DataFrame()

        mature_target = mature_all[
            mature_all["institution_name"].str.contains(self.target_bank, case=False, na=False)
        ].copy()
        mature = mature_target if len(mature_target) >= n else mature_all

        dists = haversine_vectorized(lat, lon, mature["latitude"].values, mature["longitude"].values)
        mature["distance_miles"] = dists
        nearest = mature.nsmallest(n, "distance_miles")
        cols = ["branch_name", "institution_name", "city", "county", "deposits_millions",
                "branch_age_years", "distance_miles"]
        return nearest[[c for c in cols if c in nearest.columns]]

    def _compute_target_bank_stats(self) -> dict:
        """Compute target-bank deposit distribution context for calibration."""
        if self.sod_df.empty or "deposits" not in self.sod_df.columns:
            return {}

        target = self.sod_df[
            self.sod_df["institution_name"].str.contains(self.target_bank, case=False, na=False)
        ].copy()
        if target.empty:
            return {}

        target = target[target["deposits"].fillna(0) > 0]
        if "branch_age_years" in target.columns:
            mature = target[target["branch_age_years"].fillna(0) >= 3]
            if len(mature) >= 8:
                target = mature
        if target.empty:
            return {}

        deps = pd.to_numeric(target["deposits"], errors="coerce").dropna()
        if deps.empty:
            return {}

        return {
            "n_branches": int(len(deps)),
            "mean": float(deps.mean()),
            "median": float(deps.median()),
            "min": float(deps.min()),
            "max": float(deps.max()),
            "variance": float(deps.var(ddof=0)),
            "std": float(deps.std(ddof=0)),
            "p10": float(np.quantile(deps, 0.10)),
            "p90": float(np.quantile(deps, 0.90)),
        }

    def _apply_bank_context(self, raw_prediction: float) -> tuple[float, dict]:
        """Calibrate raw prediction toward selected-bank deposit profile."""
        stats = self._target_bank_deposit_stats
        if not stats or stats.get("n_branches", 0) < 5:
            return raw_prediction, {
                "applied": False,
                "raw_yr5": raw_prediction,
                "calibrated_yr5": raw_prediction,
                "context_weight": 0.0,
                "reason": "Insufficient target-bank history for calibration.",
            }

        median = float(stats.get("median", raw_prediction))
        std = float(max(stats.get("std", 0.0), 1.0))
        z = (raw_prediction - median) / std
        z_capped = float(np.clip(z, -2.5, 2.5))
        robust = median + z_capped * std

        low_bound = float(stats.get("min", robust)) * 0.80
        high_bound = float(stats.get("max", robust)) * 1.20
        robust = float(np.clip(robust, low_bound, high_bound))

        n_hist = int(stats.get("n_branches", 0))
        context_weight = float(min(0.65, 0.25 + np.log1p(max(n_hist, 1)) / 8.0))
        calibrated = float((1 - context_weight) * raw_prediction + context_weight * robust)
        calibrated = float(max(calibrated, 0.0))

        return calibrated, {
            "applied": True,
            "raw_yr5": raw_prediction,
            "robust_yr5": robust,
            "calibrated_yr5": calibrated,
            "context_weight": context_weight,
            "z_score_raw_vs_median": z,
            "z_score_capped": z_capped,
            "bounds": {"low": low_bound, "high": high_bound},
        }
