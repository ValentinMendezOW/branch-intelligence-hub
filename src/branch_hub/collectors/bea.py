"""BEA data collector for county GDP and personal income."""

import logging
from typing import Optional

import pandas as pd
import requests

from branch_hub.utils.caching import cache_get, cache_put, stale_cache, SOURCE_CACHE_TTL

logger = logging.getLogger(__name__)


class BEACollector:
    BASE_URL = "https://apps.bea.gov/api/data"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def get_county_gdp(
        self, state_fips: str, year: Optional[str] = None, use_cache: bool = True,
    ) -> pd.DataFrame:
        # Versioned because CAGDP1 line 1 reports thousands, not millions.
        cache_key = f"bea_gdp_v2_{state_fips}_{year or 'latest'}"
        if use_cache:
            cached = cache_get(cache_key, max_age_seconds=SOURCE_CACHE_TTL)
            if cached is not None:
                return cached

        params = {
            "UserID": self.api_key, "method": "GetData",
            "datasetname": "Regional", "TableName": "CAGDP1",
            "LineCode": "1", "Year": str(year) if year is not None else "LAST5",
            "GeoFips": "COUNTY", "ResultFormat": "JSON",
        }
        try:
            resp = requests.get(self.BASE_URL, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            df = pd.DataFrame(data["BEAAPI"]["Results"]["Data"])
            df["DataValue"] = pd.to_numeric(df["DataValue"].str.replace(",", ""), errors="coerce")
            df = df.rename(columns={
                "GeoFips": "county_fips", "GeoName": "county_name", "DataValue": "gdp_millions",
            })
            df = df[df["county_fips"].str.startswith(state_fips)]
            df["gdp_year"] = pd.to_numeric(df["TimePeriod"], errors="coerce")
            if year is None:
                df = df[df["gdp_year"] == df["gdp_year"].max()].copy()
            # Keep real GDP in millions of chained dollars; retain the base year.
            multiplier = pd.to_numeric(df["UNIT_MULT"], errors="coerce")
            df["gdp_millions"] = df["gdp_millions"] * (10.0 ** multiplier) / 1_000_000
            df["gdp_units"] = df["CL_UNIT"].str.replace("Thousands", "Millions", regex=False)
            result = df[["county_fips", "county_name", "gdp_millions", "gdp_year", "gdp_units"]].copy()
            if use_cache:
                cache_put(cache_key, result)
            return result
        except Exception:
            logger.error("BEA GDP fetch failed for state %s", state_fips)
            return stale_cache(cache_key) if use_cache else pd.DataFrame()
