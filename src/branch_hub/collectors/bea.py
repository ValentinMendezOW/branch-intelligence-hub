"""BEA data collector for county GDP and personal income."""

import logging
from typing import Optional

import pandas as pd
import requests

from branch_hub.utils.caching import cache_get, cache_put

logger = logging.getLogger(__name__)


class BEACollector:
    BASE_URL = "https://apps.bea.gov/api/data"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def get_county_gdp(
        self, state_fips: str, year: str = "2022", use_cache: bool = True,
    ) -> pd.DataFrame:
        cache_key = f"bea_gdp_{state_fips}_{year}"
        if use_cache:
            cached = cache_get(cache_key)
            if cached is not None:
                return cached

        params = {
            "UserID": self.api_key, "method": "GetData",
            "datasetname": "Regional", "TableName": "CAGDP1",
            "LineCode": "1", "Year": year,
            "GeoFips": "COUNTY", "ResultFormat": "JSON",
        }
        try:
            resp = requests.get(self.BASE_URL, params=params, timeout=60)
            data = resp.json()
            df = pd.DataFrame(data["BEAAPI"]["Results"]["Data"])
            df["DataValue"] = pd.to_numeric(df["DataValue"].str.replace(",", ""), errors="coerce")
            df = df.rename(columns={
                "GeoFips": "county_fips", "GeoName": "county_name", "DataValue": "gdp_millions",
            })
            df = df[df["county_fips"].str.startswith(state_fips)]
            if use_cache:
                cache_put(cache_key, df[["county_fips", "county_name", "gdp_millions"]])
            return df[["county_fips", "county_name", "gdp_millions"]]
        except Exception as e:
            logger.error("BEA GDP fetch error: %s", e)
            return pd.DataFrame()
