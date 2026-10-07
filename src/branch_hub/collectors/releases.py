"""Discover published vintages instead of treating the calendar year as data."""

from datetime import datetime, timezone
import logging

import pandas as pd
import requests

from branch_hub.utils.caching import cache_get, cache_put, SOURCE_CACHE_TTL

logger = logging.getLogger(__name__)


def get_release(source: str) -> dict:
    """Return newest published year and discovery status, cached for one day.

    A failed discovery retains the last known release without claiming it is
    current. The initial fallback is a known historical vintage, not a forecast.
    """
    if source not in {"fdic", "census"}:
        raise ValueError(f"Unsupported release source: {source}")
    key = f"published_release_v1_{source}"
    cached = cache_get(key, max_age_seconds=SOURCE_CACHE_TTL)
    if cached is not None:
        return cached.iloc[0].to_dict()
    try:
        if source == "fdic":
            response = requests.get(
                "https://api.fdic.gov/banks/sod",
                params={"fields": "YEAR", "sort_by": "YEAR", "sort_order": "DESC", "limit": 1, "format": "json"},
                timeout=20,
            )
            response.raise_for_status()
            year = int(response.json()["data"][0]["data"]["YEAR"])
        else:
            response = requests.get("https://api.census.gov/data.json", timeout=30)
            response.raise_for_status()
            year = max(int(d["c_vintage"]) for d in response.json()["dataset"] if d.get("c_dataset") == ["acs", "acs5"])
        if not 1994 <= year <= datetime.now(timezone.utc).year:
            raise ValueError("Unexpected published year")
        release = {"year": year, "verified": True, "checked_at": datetime.now(timezone.utc).isoformat()}
        cache_put(key, pd.DataFrame([release]))
        return release
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
        logger.warning("Could not verify latest %s release; retaining last known vintage", source)
        previous = cache_get(key)
        return {
            "year": int(previous.iloc[0]["year"]) if previous is not None else 2024,
            "verified": False,
            "checked_at": previous.iloc[0]["checked_at"] if previous is not None else "Unknown",
        }
