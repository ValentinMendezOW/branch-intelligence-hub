"""Evaluation metrics shared across backtests and models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error. Ignores zeros in actual."""
    mask = actual != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def log_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """MAPE in log-space (more robust for heavy-tailed deposits)."""
    la = np.log1p(np.maximum(actual, 0))
    lp = np.log1p(np.maximum(predicted, 0))
    mask = la > 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((la[mask] - lp[mask]) / la[mask])) * 100)


def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean signed error (positive = over-predict)."""
    return float(np.mean(predicted - actual))


def hit_rate_at_n(
    recommended_latlons: np.ndarray,
    actual_latlons: np.ndarray,
    match_radius_miles: float = 3.0,
    n: Optional[int] = None,
) -> dict:
    """Backtest matching: how many recommended sites have an actual opening nearby.

    Returns dict with hit_rate, recall, mean_distance_to_hit.
    """
    from branch_hub.geo.distance import haversine_vectorized

    if n is not None:
        recommended_latlons = recommended_latlons[:n]

    hits = 0
    matched_actuals = set()
    distances_to_hit: list[float] = []

    for rlat, rlon in recommended_latlons:
        dists = haversine_vectorized(
            rlat, rlon, actual_latlons[:, 0], actual_latlons[:, 1]
        )
        min_idx = int(np.argmin(dists))
        min_dist = dists[min_idx]
        if min_dist <= match_radius_miles:
            hits += 1
            matched_actuals.add(min_idx)
            distances_to_hit.append(min_dist)

    n_rec = len(recommended_latlons)
    n_act = len(actual_latlons)
    return {
        "hit_rate": hits / n_rec if n_rec else 0.0,
        "recall": len(matched_actuals) / n_act if n_act else 0.0,
        "hits": hits,
        "n_recommended": n_rec,
        "n_actual": n_act,
        "mean_distance_to_hit": float(np.mean(distances_to_hit)) if distances_to_hit else np.nan,
    }
