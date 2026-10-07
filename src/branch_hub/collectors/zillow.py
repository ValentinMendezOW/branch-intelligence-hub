"""Zillow ZHVI data collector for home value indices."""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from branch_hub.utils.caching import cache_get, cache_put, stale_cache, SOURCE_CACHE_TTL

logger = logging.getLogger(__name__)


class ZillowCollector:
    """Fetch Zillow Home Value Index from public CSV."""

    ZHVI_URL = (
        "https://files.zillowstatic.com/research/public_csvs/zhvi/"
        "County_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
    )

    def get_county_zhvi(
        self,
        state_abbr: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        cache_key = f"zillow_zhvi_{state_abbr or 'all'}"
        if use_cache:
            cached = cache_get(cache_key, max_age_seconds=SOURCE_CACHE_TTL)
            if cached is not None:
                return cached

        logger.info("Fetching Zillow ZHVI data")
        try:
            df = pd.read_csv(self.ZHVI_URL, encoding="latin-1")
        except Exception as e:
            logger.error("Zillow ZHVI fetch error: %s", e)
            return stale_cache(cache_key) if use_cache else pd.DataFrame()

        if df.empty:
            return df

        # Extract the latest month column (last date column)
        date_cols = [c for c in df.columns if c.startswith("20")]
        if not date_cols:
            return pd.DataFrame()

        latest_col = max(date_cols)
        result = df[["RegionName", "State", "StateCodeFIPS", "MunicipalCodeFIPS"]].copy()
        result = result.rename(columns={
            "RegionName": "county_name",
            "State": "state_abbr",
            "StateCodeFIPS": "state_fips",
            "MunicipalCodeFIPS": "county_fips_3",
        })
        result["zhvi_latest"] = pd.to_numeric(df[latest_col], errors="coerce")
        result["zhvi_date"] = latest_col

        if state_abbr:
            result = result[result["state_abbr"] == state_abbr]

        result = result.dropna(subset=["zhvi_latest"])

        if use_cache and not result.empty:
            cache_put(cache_key, result)
        return result
