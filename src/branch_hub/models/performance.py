"""Market-Specific Branch Performance Analysis + Clustering.

Computes:
1. Market-adjusted baseline deposits per branch.
2. Geographic clusters based on proximity and overlap.
3. Cluster roles: redundant, defend, grow, etc.
4. Cluster-level recommendations.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from branch_hub.geo.distance import pairwise_haversine
from branch_hub.features.feature_builder import (
    build_branch_features,
    build_market_adjusted_baseline,
)

logger = logging.getLogger(__name__)


class PerformanceModel:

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

    def analyze(self, cluster_radius_miles: float = 3.0) -> dict:
        """Full performance analysis: baseline + clusters + recommendations.

        Returns dict with 'branches' DataFrame, 'clusters' summary, and 'market_posture'.
        """
        target = self._get_target_branches()
        if target.empty:
            return {"branches": pd.DataFrame(), "clusters": pd.DataFrame(), "market_posture": "Insufficient data"}

        # 1. Build features and market-adjusted baseline
        all_branches = self.sod_df if not self.sod_df.empty else self.branches_df
        featured = build_branch_features(
            target, self.demographics_df, self.target_bank, self.ta_radius,
            all_branches_df=all_branches,
        )
        featured = build_market_adjusted_baseline(featured)

        # 2. Cluster branches geographically
        featured = self._cluster_branches(featured, radius_miles=cluster_radius_miles)

        # 3. Compute cluster summaries
        clusters = self._summarize_clusters(featured)

        # 4. Market posture
        posture = self._determine_posture(featured, clusters)

        return {
            "branches": featured,
            "clusters": clusters,
            "market_posture": posture,
        }

    def _get_target_branches(self) -> pd.DataFrame:
        if not self.sod_df.empty:
            target = self.sod_df[
                self.sod_df["institution_name"].str.contains(self.target_bank, case=False, na=False)
            ].copy()
            if not target.empty:
                return target.dropna(subset=["latitude", "longitude"])
        return self.branches_df[
            self.branches_df["institution_name"].str.contains(self.target_bank, case=False, na=False)
        ].dropna(subset=["latitude", "longitude"]).copy()

    def _cluster_branches(self, df: pd.DataFrame, radius_miles: float = 3.0) -> pd.DataFrame:
        """Cluster branches using DBSCAN on haversine distance."""
        if len(df) < 2:
            df["cluster_id"] = 0
            df["nearest_peer_miles"] = np.nan
            return df

        coords = df[["latitude", "longitude"]].values
        dist_matrix = pairwise_haversine(coords[:, 0], coords[:, 1])

        # DBSCAN with haversine precomputed distances
        clustering = DBSCAN(
            eps=radius_miles, min_samples=2, metric="precomputed",
        ).fit(dist_matrix)

        df = df.copy()
        df["cluster_id"] = clustering.labels_  # -1 = no cluster (singleton)
        # Rename noise points to unique cluster ids
        max_id = max(clustering.labels_) + 1
        noise_mask = df["cluster_id"] == -1
        df.loc[noise_mask, "cluster_id"] = range(max_id, max_id + noise_mask.sum())

        nearest = dist_matrix.copy()
        np.fill_diagonal(nearest, np.inf)
        df["nearest_peer_miles"] = nearest.min(axis=1)

        return df

    def _summarize_clusters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute summary metrics per cluster."""
        if "cluster_id" not in df.columns:
            return pd.DataFrame()

        count_col = next(
            (c for c in ["branch_name", "office_number", "cert", "latitude"] if c in df.columns),
            None,
        )
        if count_col is None:
            return pd.DataFrame()

        agg_spec: dict[str, tuple[str, str]] = {
            "n_branches": (count_col, "count"),
            "center_lat": ("latitude", "mean"),
            "center_lon": ("longitude", "mean"),
        }
        if "deposits" in df.columns:
            agg_spec["total_deposits"] = ("deposits", "sum")
        if "residual_pct" in df.columns:
            agg_spec["avg_residual_pct"] = ("residual_pct", "mean")

        agg = df.groupby("cluster_id").agg(**agg_spec).reset_index()
        if "total_deposits" not in agg.columns:
            agg["total_deposits"] = 0.0
        if "avg_residual_pct" not in agg.columns:
            agg["avg_residual_pct"] = 0.0

        # Coverage: average ta_population
        if "ta_population" in df.columns:
            pop_agg = df.groupby("cluster_id")["ta_population"].mean().reset_index()
            pop_agg.columns = ["cluster_id", "avg_ta_population"]
            agg = agg.merge(pop_agg, on="cluster_id", how="left")

        # Overlap metric: average nearest own distance
        if "nearest_peer_miles" in df.columns:
            dist_agg = df.groupby("cluster_id")["nearest_peer_miles"].mean().reset_index()
            dist_agg.columns = ["cluster_id", "avg_inter_branch_dist"]
            agg = agg.merge(dist_agg, on="cluster_id", how="left")

        # Cluster role
        agg["role"] = agg.apply(self._assign_cluster_role, axis=1)
        agg["recommendation"] = agg.apply(self._cluster_recommendation, axis=1)

        return agg

    def _assign_cluster_role(self, row) -> str:
        n = row.get("n_branches", 1)
        avg_dist = row.get("avg_inter_branch_dist", 5.0)
        residual = row.get("avg_residual_pct", 0)

        if pd.isna(avg_dist):
            avg_dist = 5.0
        if pd.isna(residual):
            residual = 0

        if n >= 3 and avg_dist < 2:
            return "Redundant"
        if residual > 10:
            return "Defend"
        if residual < -20:
            return "At Risk"
        return "Hold"

    def _cluster_recommendation(self, row) -> str:
        role = row.get("role", "Hold")
        n = row.get("n_branches", 1)
        if role == "Redundant":
            return f"Consolidate: {n} branches within tight radius. Consider closing {max(1, n-2)} and relocating."
        if role == "Defend":
            return "Strong cluster. Maintain investment and monitor competitor activity."
        if role == "At Risk":
            return "Underperforming vs market expectations. Review operations, staffing, and format."
        return "Stable performance. Monitor and maintain."

    def _determine_posture(self, branches_df: pd.DataFrame, clusters_df: pd.DataFrame) -> str:
        """Overall market posture: Grow / Defend / Hold / Monitor / Exit."""
        if branches_df.empty:
            return "Insufficient data"

        avg_residual = branches_df.get("residual_pct", pd.Series([0])).mean()
        n_branches = len(branches_df)
        n_redundant = len(clusters_df[clusters_df["role"] == "Redundant"]) if not clusters_df.empty else 0

        if pd.isna(avg_residual):
            avg_residual = 0

        if avg_residual > 10 and n_redundant == 0:
            return "Grow"
        if avg_residual > 0 and n_redundant <= 1:
            return "Defend"
        if avg_residual < -10 and n_redundant > 2:
            return "Exit / Restructure"
        if n_redundant > 1:
            return "Optimize"
        return "Hold"
