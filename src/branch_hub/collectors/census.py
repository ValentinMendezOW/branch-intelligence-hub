"""Census ACS data collector for demographics."""

import logging
from typing import Optional

import pandas as pd
import requests

from branch_hub.utils.caching import cache_get, cache_put

logger = logging.getLogger(__name__)


class CensusCollector:
    """Fetch ACS 5-year data from Census Bureau API."""

    BASE_URL = "https://api.census.gov/data"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def get_county_demographics(
        self, state_fips: str, year: int = 2022, use_cache: bool = True,
    ) -> pd.DataFrame:
        cache_key = f"census_county_{state_fips}_{year}"
        if use_cache:
            cached = cache_get(cache_key)
            if cached is not None:
                return cached

        logger.info("Fetching Census ACS for state %s year %d", state_fips, year)
        url = f"{self.BASE_URL}/{year}/acs/acs5"
        variables = [
            "NAME",
            "B01003_001E",  # population
            "B19013_001E",  # median income
            "B19001_001E",  # total HH income dist
            "B19001_014E", "B19001_015E", "B19001_016E", "B19001_017E",  # high income
            "B25077_001E",  # median home value
            "B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E",  # education
            "B23025_005E", "B23025_002E",  # unemployment
            "B01002_001E",  # median age
            "B11001_001E",  # total households
        ]
        params = {
            "get": ",".join(variables),
            "for": "county:*",
            "in": f"state:{state_fips}",
        }
        if self.api_key:
            params["key"] = self.api_key
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            df = pd.DataFrame(data[1:], columns=data[0])
            for col in df.columns:
                if col not in ("NAME", "state", "county"):
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            df["population"] = df["B01003_001E"]
            df["median_income"] = df["B19013_001E"]
            df["median_home_value"] = df["B25077_001E"]
            df["median_age"] = df["B01002_001E"]
            df["total_households"] = df["B11001_001E"]
            df["high_income_households"] = (
                df["B19001_014E"] + df["B19001_015E"]
                + df["B19001_016E"] + df["B19001_017E"]
            )
            df["pct_high_income"] = (df["high_income_households"] / df["B19001_001E"] * 100).fillna(0)
            df["college_educated"] = (
                df["B15003_022E"] + df["B15003_023E"]
                + df["B15003_024E"] + df["B15003_025E"]
            )
            df["unemployment_rate"] = (df["B23025_005E"] / df["B23025_002E"] * 100).fillna(0)
            df["county_fips"] = df["state"].str.zfill(2) + df["county"].str.zfill(3)

            if use_cache:
                cache_put(cache_key, df)
            return df
        except Exception as e:
            logger.error("Census fetch error: %s", e)
            return pd.DataFrame()

    def get_tract_demographics(
        self, state_fips: str, county_fips: str, year: int = 2022,
    ) -> pd.DataFrame:
        """Fetch tract-level demographics for finer-grained analysis."""
        url = f"{self.BASE_URL}/{year}/acs/acs5"
        variables = ["NAME", "B01003_001E", "B19013_001E", "B11001_001E", "B25077_001E"]
        params = {
            "get": ",".join(variables),
            "for": "tract:*",
            "in": f"state:{state_fips} county:{county_fips}",
        }
        if self.api_key:
            params["key"] = self.api_key
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            df = pd.DataFrame(data[1:], columns=data[0])
            for col in df.columns:
                if col not in ("NAME", "state", "county", "tract"):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df["population"] = df["B01003_001E"]
            df["median_income"] = df["B19013_001E"]
            df["total_households"] = df["B11001_001E"]
            df["median_home_value"] = df["B25077_001E"]
            df["tract_fips"] = df["state"].str.zfill(2) + df["county"].str.zfill(3) + df["tract"].str.zfill(6)
            return df
        except Exception as e:
            logger.error("Census tract fetch error: %s", e)
            return pd.DataFrame()


def add_lmi_indicators(demographics_df: pd.DataFrame) -> pd.DataFrame:
    """Add Low-to-Moderate Income and CRA priority indicators.

    LMI threshold = 80% of state median income.
    CRA priority: Standard / High (LMI + pop>50K) / Critical (LMI + pop>100K).
    """
    if demographics_df.empty or "median_income" not in demographics_df.columns:
        return demographics_df

    df = demographics_df.copy()
    state_median = df["median_income"].median()
    lmi_threshold = state_median * 0.80

    df["is_lmi"] = df["median_income"] < lmi_threshold
    df["lmi_status"] = df["is_lmi"].map({True: "LMI", False: "Non-LMI"})

    pop = df.get("population", pd.Series(0, index=df.index))
    df["cra_priority"] = "Standard"
    df.loc[df["is_lmi"] & (pop > 50_000), "cra_priority"] = "High"
    df.loc[df["is_lmi"] & (pop > 100_000), "cra_priority"] = "Critical"

    return df
