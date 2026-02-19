"""Greenfield Model: recommend new branch locations (openings).

Core approach:
1. Generate candidate sites via H3 grid filtered by demand thresholds.
2. Extract trade-area features per candidate.
3. Score candidates using a trained model (expected yr-5 deposits).
4. Estimate cannibalization via Huff gravity.
5. Rank by net incremental deposits.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from branch_hub.geo.h3_utils import generate_h3_grid, add_h3_column
from branch_hub.geo.distance import haversine_vectorized
from branch_hub.features.feature_builder import build_candidate_features, calculate_hhi
from branch_hub.optimizers.huff import estimate_cannibalization

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "ta_population", "ta_households", "ta_median_income",
    "ta_competitor_count", "ta_own_count", "ta_total_branches",
    "ta_hhi", "ta_dist_weighted_intensity", "ta_total_deposits",
]


class GreenfieldModel:
    """Recommend top-N locations for new branch openings."""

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
        self.model: Optional[GradientBoostingRegressor] = None
        self.feature_importances_: Optional[dict] = None

    def train(self) -> dict:
        """Train deposit-prediction model on existing branches with deposits.

        Returns dict with r2, feature importances.
        """
        df = self.sod_df.dropna(subset=["latitude", "longitude"]).copy()
        if df.empty or "deposits" not in df.columns:
            return {"error": "No SOD data with coordinates available"}

        # Build features for existing branches
        candidates = df[["latitude", "longitude"]].copy()
        candidates["candidate_id"] = range(len(candidates))
        feat = build_candidate_features(
            candidates, self.branches_df, self.demographics_df,
            self.target_bank, self.ta_radius,
        )
        feat["deposits"] = df["deposits"].values[:len(feat)]

        available = [c for c in FEATURE_COLS if c in feat.columns]
        mask = feat[available + ["deposits"]].notna().all(axis=1) & (feat["deposits"] > 0)
        train_df = feat[mask]

        if len(train_df) < 30:
            return {"error": f"Only {len(train_df)} usable training rows (need 30+)"}

        X = train_df[available].values
        y = np.log1p(train_df["deposits"].values)

        self.model = GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42,
        )
        self.model.fit(X, y)
        self._feature_names = available
        self.feature_importances_ = dict(zip(available, self.model.feature_importances_))

        r2 = self.model.score(X, y)
        logger.info("Greenfield model trained: R²=%.3f on %d branches", r2, len(train_df))
        return {"r2": r2, "n_train": len(train_df), "importances": self.feature_importances_}

    def generate_candidates(
        self,
        lat_min: float, lat_max: float,
        lon_min: float, lon_max: float,
        min_population: float = 10_000,
        min_distance_own: float = 1.0,
        max_candidates: int = 500,
    ) -> pd.DataFrame:
        """Generate and filter candidate sites."""
        grid = generate_h3_grid(lat_min, lat_max, lon_min, lon_max)
        grid["candidate_id"] = range(len(grid))

        # Filter by minimum distance from own branches
        own = self.branches_df[
            self.branches_df["institution_name"].str.contains(self.target_bank, case=False, na=False)
        ].dropna(subset=["latitude", "longitude"])
        if not own.empty:
            keep = []
            for _, row in grid.iterrows():
                dists = haversine_vectorized(
                    row["latitude"], row["longitude"],
                    own["latitude"].values, own["longitude"].values,
                )
                if dists.min() >= min_distance_own:
                    keep.append(row.name)
            grid = grid.loc[keep]

        # Sample if too many
        if len(grid) > max_candidates:
            grid = grid.sample(max_candidates, random_state=42)
            grid["candidate_id"] = range(len(grid))

        # Build features
        feat = build_candidate_features(
            grid.reset_index(drop=True),
            self.branches_df, self.demographics_df,
            self.target_bank, self.ta_radius,
        )

        # Filter by minimum trade-area population
        if "ta_population" in feat.columns:
            pop = pd.to_numeric(feat["ta_population"], errors="coerce")
            # Only enforce population threshold when demographic enrichment produced
            # meaningful non-zero population values.
            if pop.notna().any() and float(pop.max()) > 0:
                feat = feat[pop >= min_population]

        return feat.reset_index(drop=True)

    def score_candidates(self, candidates_df: pd.DataFrame) -> pd.DataFrame:
        """Score candidates with the trained model."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call .train() first.")

        df = candidates_df.copy()
        available = [c for c in self._feature_names if c in df.columns]
        mask = df[available].notna().all(axis=1)

        df["expected_deposits_yr5"] = 0.0
        if mask.sum() > 0:
            X = df.loc[mask, available].values
            df.loc[mask, "expected_deposits_yr5"] = np.expm1(self.model.predict(X))

        # Cannibalization
        own = self.branches_df[
            self.branches_df["institution_name"].str.contains(self.target_bank, case=False, na=False)
        ].dropna(subset=["latitude", "longitude"])
        own_deposits = own["deposits"].fillna(0).values if "deposits" in own.columns else np.zeros(len(own))

        cannibalizations = []
        for _, row in df.iterrows():
            if own.empty or row["expected_deposits_yr5"] <= 0:
                cannibalizations.append({"cannibalized": 0, "net_incremental": row["expected_deposits_yr5"]})
            else:
                result = estimate_cannibalization(
                    row["latitude"], row["longitude"],
                    own["latitude"].values, own["longitude"].values,
                    own_deposits, row["expected_deposits_yr5"],
                )
                cannibalizations.append(result)

        cann_df = pd.DataFrame(cannibalizations)
        df["cannibalization"] = cann_df["cannibalized"].values
        df["net_incremental"] = cann_df["net_incremental"].values

        # Top drivers per candidate
        if self.feature_importances_:
            sorted_feats = sorted(self.feature_importances_.items(), key=lambda x: -x[1])
            df["top_drivers"] = [
                ", ".join(f[0] for f in sorted_feats[:5])
            ] * len(df)

        df = df.sort_values("net_incremental", ascending=False).reset_index(drop=True)
        df["rank"] = range(1, len(df) + 1)
        return df
