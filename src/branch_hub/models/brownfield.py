"""Brownfield Model: recommend closings, relocations, and reformats.

For each existing branch, compute:
  1. Value score = market-adjusted expected deposits vs actual (execution residual)
  2. Coverage importance = population served, distance to next-nearest own branch
  3. Overlap score = proximity to other own branches (cannibalization)

Then recommend: Close / Relocate / Reformat / Keep.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from branch_hub.geo.distance import haversine_vectorized
from branch_hub.features.feature_builder import (
    build_branch_features,
    build_market_adjusted_baseline,
)

logger = logging.getLogger(__name__)


class BrownfieldModel:

    def __init__(
        self,
        branches_df: pd.DataFrame,
        sod_df: pd.DataFrame,
        demographics_df: pd.DataFrame,
        target_bank: str,
        trade_area_radius: float = 3.0,
    ):
        self.branches_df = branches_df
        self.sod_df = sod_df
        self.demographics_df = demographics_df
        self.target_bank = target_bank
        self.ta_radius = trade_area_radius

    def analyze(self) -> pd.DataFrame:
        """Run full brownfield analysis on target bank branches.

        Returns DataFrame with value/coverage/overlap scores and recommended action.
        """
        # Get target bank branches with deposits
        target = self._get_target_branches()
        if target.empty:
            return pd.DataFrame()

        # 1. Build features + market-adjusted baseline
        # Pass full branch universe for accurate competitor counting
        all_branches = self.sod_df if not self.sod_df.empty else self.branches_df
        featured = build_branch_features(
            target, self.demographics_df, self.target_bank, self.ta_radius,
            all_branches_df=all_branches,
        )
        featured = build_market_adjusted_baseline(featured)

        # 2. Value score: normalized residual
        featured["value_score"] = self._normalize(featured.get("residual_pct", pd.Series()))

        # 3. Coverage importance
        featured = self._add_coverage_scores(featured)

        # 4. Overlap / cannibalization
        featured = self._add_overlap_scores(featured)
        featured = self._add_competitor_proximity(featured)

        # 5. Recommend actions
        featured["recommended_action"] = featured.apply(self._recommend_action, axis=1)
        featured["action_rationale"] = featured.apply(self._action_rationale, axis=1)

        # Estimate impact
        featured["deposits_at_risk"] = featured["deposits"].fillna(0)
        featured["estimated_retention_pct"] = featured.apply(self._retention_estimate, axis=1)
        featured["deposits_retained"] = featured["deposits_at_risk"] * featured["estimated_retention_pct"] / 100

        cols = [
            "branch_name", "city", "county", "latitude", "longitude",
            "deposits", "expected_deposits",
            "residual", "residual_pct", "value_score", "coverage_importance",
            "overlap_score", "nearest_own_distance_miles",
            "nearest_competitor_distance_miles", "competitor_pressure_score",
            "recommended_action", "action_rationale",
            "deposits_at_risk", "estimated_retention_pct", "deposits_retained",
        ]
        return featured[[c for c in cols if c in featured.columns]]

    def build_scenario(
        self,
        analysis_df: pd.DataFrame,
        actions_override: Optional[dict] = None,
        min_branches_per_county: int = 1,
    ) -> dict:
        """Build a scenario with totals.

        actions_override: {branch_name: "Close"/"Relocate"/"Reformat"/"Keep"}
        """
        df = analysis_df.copy()
        if actions_override:
            for branch, action in actions_override.items():
                df.loc[df["branch_name"] == branch, "recommended_action"] = action

        close_mask = df["recommended_action"] == "Close"
        relocate_mask = df["recommended_action"] == "Relocate"
        reformat_mask = df["recommended_action"] == "Reformat"

        return {
            "total_branches": len(df),
            "close_count": int(close_mask.sum()),
            "relocate_count": int(relocate_mask.sum()),
            "reformat_count": int(reformat_mask.sum()),
            "keep_count": int((df["recommended_action"] == "Keep").sum()),
            "deposits_at_risk": float(df.loc[close_mask, "deposits_at_risk"].sum()),
            "estimated_deposits_retained": float(df.loc[close_mask, "deposits_retained"].sum()),
            "cost_savings_proxy": int(close_mask.sum()) * 500_000 + int(reformat_mask.sum()) * 200_000,
        }

    # ---- Internal helpers ----

    def _get_target_branches(self) -> pd.DataFrame:
        if not self.sod_df.empty:
            target = self.sod_df[
                self.sod_df["institution_name"].str.contains(self.target_bank, case=False, na=False)
            ].copy()
            if not target.empty:
                return target
        return self.branches_df[
            self.branches_df["institution_name"].str.contains(self.target_bank, case=False, na=False)
        ].copy()

    def _normalize(self, series: pd.Series) -> pd.Series:
        if series.empty or series.isna().all():
            return series
        mn, mx = series.min(), series.max()
        if mx == mn:
            return pd.Series(50.0, index=series.index)
        return ((series - mn) / (mx - mn) * 100).round(1)

    def _add_coverage_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Population coverage proxy: ta_population
        pop = df.get("ta_population", pd.Series(0, index=df.index))
        df["coverage_importance"] = self._normalize(pop)

        # Distance to next nearest own branch
        valid = df.dropna(subset=["latitude", "longitude"])
        if len(valid) > 1:
            lats = valid["latitude"].values
            lons = valid["longitude"].values
            nearest_dists = []
            for i in range(len(lats)):
                others_mask = np.arange(len(lats)) != i
                if others_mask.sum() == 0:
                    nearest_dists.append(np.nan)
                    continue
                dists = haversine_vectorized(lats[i], lons[i], lats[others_mask], lons[others_mask])
                nearest_dists.append(float(dists.min()))
            df.loc[valid.index, "nearest_own_distance_miles"] = nearest_dists
        else:
            df["nearest_own_distance_miles"] = np.nan
        return df

    def _add_overlap_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Overlap = inverse of distance to nearest own branch (closer = more overlap)
        dist = df.get("nearest_own_distance_miles", pd.Series(np.nan, index=df.index))
        overlap = 100 / (1 + dist.fillna(10))
        df["overlap_score"] = overlap.round(1)
        return df

    def _add_competitor_proximity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add nearest competitor distance and pressure proxy score."""
        df = df.copy()
        universe = self.sod_df if not self.sod_df.empty else self.branches_df
        competitors = universe[
            ~universe["institution_name"].str.contains(self.target_bank, case=False, na=False)
        ].dropna(subset=["latitude", "longitude"])

        if competitors.empty:
            df["nearest_competitor_distance_miles"] = np.nan
            df["competitor_pressure_score"] = 0.0
            return df

        valid = df.dropna(subset=["latitude", "longitude"])
        nearest = []
        comp_lats = competitors["latitude"].values
        comp_lons = competitors["longitude"].values
        for _, row in valid.iterrows():
            dists = haversine_vectorized(row["latitude"], row["longitude"], comp_lats, comp_lons)
            nearest.append(float(dists.min()) if len(dists) else np.nan)

        df.loc[valid.index, "nearest_competitor_distance_miles"] = nearest
        pressure = 100 / (1 + df["nearest_competitor_distance_miles"].fillna(20))
        df["competitor_pressure_score"] = pressure.round(1)
        return df

    def _recommend_action(self, row) -> str:
        value = row.get("value_score", 50)
        coverage = row.get("coverage_importance", 50)
        overlap = row.get("overlap_score", 0)
        competitor_pressure = row.get("competitor_pressure_score", 0)

        if pd.isna(value):
            value = 50
        if pd.isna(coverage):
            coverage = 50
        if pd.isna(overlap):
            overlap = 0
        if pd.isna(competitor_pressure):
            competitor_pressure = 0

        # Low value + low coverage + high overlap = Close
        if value < 30 and coverage < 40 and overlap > 60 and competitor_pressure < 65:
            return "Close"
        # If local competition is intense, prefer reformat over full close
        if value < 35 and coverage < 45 and overlap > 60 and competitor_pressure >= 65:
            return "Reformat"
        # Good value but high overlap = Relocate
        if value > 40 and overlap > 70:
            return "Relocate"
        # Low value but important coverage = Reformat
        if value < 40 and coverage > 50:
            return "Reformat"
        return "Keep"

    def _action_rationale(self, row) -> str:
        action = row.get("recommended_action", "Keep")
        parts = []
        pressure = row.get("competitor_pressure_score", np.nan)
        pressure_txt = ""
        if pd.notna(pressure):
            if pressure >= 70:
                pressure_txt = " High nearby competitor pressure."
            elif pressure < 40:
                pressure_txt = " Limited nearby competitor pressure."

        if action == "Close":
            parts.append("Low value score + low coverage importance + high overlap with nearby branch." + pressure_txt)
        elif action == "Relocate":
            parts.append("Decent performance but high overlap; relocating could capture incremental demand." + pressure_txt)
        elif action == "Reformat":
            parts.append("Underperforming but still strategically relevant; reformat to lower cost model." + pressure_txt)
        else:
            parts.append("Strong performance or critical coverage." + pressure_txt)
        return "; ".join(parts)

    def _retention_estimate(self, row) -> float:
        """Estimate % of deposits retained if branch closes (customers migrate to nearest)."""
        dist = row.get("nearest_own_distance_miles", np.nan)
        if pd.isna(dist):
            return 30.0
        if dist < 2:
            return 80.0
        if dist < 5:
            return 60.0
        if dist < 10:
            return 40.0
        return 25.0
