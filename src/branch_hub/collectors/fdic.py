"""FDIC data collector: branch locations and Summary-of-Deposits."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import List, Optional

import pandas as pd
import requests

from branch_hub.utils.caching import cache_get, cache_put, stale_cache, SOURCE_CACHE_TTL
from branch_hub.collectors.releases import get_release

logger = logging.getLogger(__name__)


def _normalize_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Cast object columns to pandas string dtype for stable parquet writes."""
    out = df.copy()
    obj_cols = out.select_dtypes(include=["object"]).columns
    for col in obj_cols:
        out[col] = out[col].astype("string")
    return out


def _with_sod_age(df: pd.DataFrame) -> pd.DataFrame:
    """Historical deposit ages use the observation year, including cached rows."""
    if not df.empty and {"year", "year_opened"}.issubset(df.columns):
        df["branch_age_years"] = pd.to_numeric(df["year"], errors="coerce") - pd.to_numeric(df["year_opened"], errors="coerce")
    return df


class FDICCollector:
    """Fetch branch data from FDIC locations API."""

    BASE_URL = "https://api.fdic.gov/banks/locations"

    def get_state_branches(self, state_name: str, use_cache: bool = True) -> pd.DataFrame:
        cache_key = f"fdic_branches_{state_name}"
        if use_cache:
            cached = cache_get(cache_key, max_age_seconds=SOURCE_CACHE_TTL)
            if cached is not None:
                return cached

        logger.info("Fetching FDIC branches for %s", state_name)
        params = {
            "filters": f'STNAME:"{state_name}"',
            "fields": "NAME,OFFNAME,ADDRESS,CITY,COUNTY,STNAME,STALP,ZIP,LATITUDE,LONGITUDE,"
                      "CERT,BKCLASS,SERVTYPE_DESC,CBSA,CBSA_METRO,CBSA_METRO_NAME,ESTYMD,ACQDATE,OFFNUM",
            "format": "json",
            "limit": 10_000,
            "offset": 0,
        }
        all_data: list[dict] = []
        while True:
            try:
                resp = requests.get(self.BASE_URL, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                if not data["data"]:
                    break
                for rec in data["data"]:
                    all_data.append(rec.get("data", rec))
                if len(data["data"]) < params["limit"]:
                    break
                params["offset"] += params["limit"]
                time.sleep(0.3)
            except Exception:
                logger.error("FDIC branch fetch failed; incomplete response discarded")
                return stale_cache(cache_key) if use_cache else pd.DataFrame()

        df = pd.DataFrame(all_data)
        if df.empty:
            return df

        df = df.rename(columns={
            "NAME": "institution_name", "OFFNAME": "branch_name",
            "ADDRESS": "address", "CITY": "city", "COUNTY": "county",
            "STNAME": "state", "STALP": "state_abbr", "ZIP": "zip_code",
            "LATITUDE": "latitude", "LONGITUDE": "longitude",
            "CERT": "cert", "BKCLASS": "bank_class",
            "SERVTYPE_DESC": "service_type",
            "CBSA": "cbsa_name", "CBSA_METRO": "cbsa_code",
            "CBSA_METRO_NAME": "cbsa_metro_name",
            "ESTYMD": "established_date", "ACQDATE": "acquired_date",
            "OFFNUM": "office_number",
        })
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["office_number"] = pd.to_numeric(df["office_number"], errors="coerce")
        df["cert"] = df["cert"].astype(str)
        df["established_date"] = pd.to_datetime(df["established_date"], format="%m/%d/%Y", errors="coerce")
        df["acquired_date"] = pd.to_datetime(df["acquired_date"], format="%m/%d/%Y", errors="coerce")
        df["branch_age_years"] = df["established_date"].apply(
            lambda x: datetime.now().year - x.year if pd.notna(x) else None
        )
        df["year_opened"] = df["established_date"].dt.year

        df = _normalize_object_columns(df)
        if use_cache:
            cache_put(cache_key, df)
        return df

    def get_all_branches(self, use_cache: bool = True) -> pd.DataFrame:
        """Fetch all US branch locations from FDIC locations API."""
        cache_key = "fdic_branches_national"
        if use_cache:
            cached = cache_get(cache_key, max_age_seconds=SOURCE_CACHE_TTL)
            if cached is not None:
                return cached

        logger.info("Fetching FDIC branches for all states")
        params = {
            "fields": "NAME,OFFNAME,ADDRESS,CITY,COUNTY,STNAME,STALP,ZIP,LATITUDE,LONGITUDE,"
                      "CERT,BKCLASS,SERVTYPE_DESC,CBSA,CBSA_METRO,CBSA_METRO_NAME,ESTYMD,ACQDATE,OFFNUM",
            "format": "json",
            "limit": 10_000,
            "offset": 0,
        }
        all_data: list[dict] = []
        while True:
            try:
                resp = requests.get(self.BASE_URL, params=params, timeout=45)
                resp.raise_for_status()
                data = resp.json()
                if not data["data"]:
                    break
                for rec in data["data"]:
                    all_data.append(rec.get("data", rec))
                if len(data["data"]) < params["limit"]:
                    break
                params["offset"] += params["limit"]
                time.sleep(0.2)
            except Exception:
                logger.error("FDIC national branch fetch failed; incomplete response discarded")
                return stale_cache(cache_key) if use_cache else pd.DataFrame()

        df = pd.DataFrame(all_data)
        if df.empty:
            return df

        df = df.rename(columns={
            "NAME": "institution_name", "OFFNAME": "branch_name",
            "ADDRESS": "address", "CITY": "city", "COUNTY": "county",
            "STNAME": "state", "STALP": "state_abbr", "ZIP": "zip_code",
            "LATITUDE": "latitude", "LONGITUDE": "longitude",
            "CERT": "cert", "BKCLASS": "bank_class",
            "SERVTYPE_DESC": "service_type",
            "CBSA": "cbsa_name", "CBSA_METRO": "cbsa_code",
            "CBSA_METRO_NAME": "cbsa_metro_name",
            "ESTYMD": "established_date", "ACQDATE": "acquired_date",
            "OFFNUM": "office_number",
        })
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["office_number"] = pd.to_numeric(df["office_number"], errors="coerce")
        df["cert"] = df["cert"].astype(str)
        df["established_date"] = pd.to_datetime(df["established_date"], format="%m/%d/%Y", errors="coerce")
        df["acquired_date"] = pd.to_datetime(df["acquired_date"], format="%m/%d/%Y", errors="coerce")
        df["branch_age_years"] = df["established_date"].apply(
            lambda x: datetime.now().year - x.year if pd.notna(x) else None
        )
        df["year_opened"] = df["established_date"].dt.year

        df = _normalize_object_columns(df)
        if use_cache:
            cache_put(cache_key, df)
        return df


class FDICSODCollector:
    """Fetch Summary of Deposits (SOD) from FDIC for deposit amounts."""

    BASE_URL = "https://api.fdic.gov/banks/sod"

    def get_state_sod(
        self, state_name: str, year: Optional[int] = None, use_cache: bool = True,
    ) -> pd.DataFrame:
        year = int(year) if year is not None else int(get_release("fdic")["year"])
        cache_key = f"fdic_sod_{state_name}_{year}"
        if use_cache:
            cached = cache_get(cache_key, max_age_seconds=SOURCE_CACHE_TTL)
            if cached is not None:
                return _with_sod_age(cached)

        logger.info("Fetching SOD for %s year %d", state_name, year)
        params = {
            "filters": f'STNAMEBR:"{state_name}" AND YEAR:{year}',
            "fields": "YEAR,CERT,UNINUMBR,BRSERTYP,DEPSUMBR,NAMEFULL,ADDRESBR,CITYBR,"
                      "STALPBR,ZIPBR,SIMS_LATITUDE,SIMS_LONGITUDE,NAMEBR,"
                      "SIMS_ESTABLISHED_DATE,CNTYNAMB,ASSET,DENOVO,SPECGRP",
            "limit": 10_000,
            "offset": 0,
            "format": "json",
        }
        all_records: list[dict] = []
        while True:
            try:
                resp = requests.get(self.BASE_URL, params=params, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                if not data["data"]:
                    break
                all_records.extend(item["data"] for item in data["data"])
                if len(data["data"]) < params["limit"]:
                    break
                params["offset"] += params["limit"]
                time.sleep(0.2)
            except Exception:
                logger.error("SOD fetch failed; incomplete response discarded")
                return _with_sod_age(stale_cache(cache_key)) if use_cache else pd.DataFrame()

        if not all_records:
            return _with_sod_age(stale_cache(cache_key)) if use_cache else pd.DataFrame()

        df = pd.DataFrame(all_records)
        df = df.rename(columns={
            "UNINUMBR": "office_number", "NAMEBR": "branch_name",
            "ADDRESBR": "address", "CITYBR": "city", "STALPBR": "state_abbr",
            "ZIPBR": "zip_code", "SIMS_LATITUDE": "latitude", "SIMS_LONGITUDE": "longitude",
            "DEPSUMBR": "deposits_thousands", "NAMEFULL": "institution_name",
            "CERT": "cert", "YEAR": "year",
            "SIMS_ESTABLISHED_DATE": "established_date",
            "CNTYNAMB": "county", "BRSERTYP": "service_type",
            "ASSET": "bank_assets", "DENOVO": "is_denovo",
            "SPECGRP": "specialization_group",
        })
        df["deposits"] = pd.to_numeric(df["deposits_thousands"], errors="coerce") * 1000
        df["deposits_millions"] = df["deposits"] / 1e6
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["established_date"] = pd.to_datetime(df["established_date"], errors="coerce")
        df["branch_age_years"] = pd.to_numeric(df["year"], errors="coerce") - df["established_date"].dt.year
        df["year_opened"] = df["established_date"].dt.year
        df["service_type"] = pd.to_numeric(df["service_type"], errors="coerce")
        df["is_denovo"] = pd.to_numeric(df["is_denovo"], errors="coerce")
        df["office_number"] = pd.to_numeric(df["office_number"], errors="coerce")
        df["cert"] = df["cert"].astype(str)

        df = _normalize_object_columns(df)
        if use_cache:
            cache_put(cache_key, df)
        return df

    def get_all_sod(
        self, year: Optional[int] = None, use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch national Summary of Deposits (SOD) for a given year."""
        year = int(year) if year is not None else int(get_release("fdic")["year"])
        cache_key = f"fdic_sod_national_{year}"
        if use_cache:
            cached = cache_get(cache_key, max_age_seconds=SOURCE_CACHE_TTL)
            if cached is not None:
                return _with_sod_age(cached)

        logger.info("Fetching national SOD for year %d", year)
        params = {
            "filters": f"YEAR:{year}",
            "fields": "YEAR,CERT,UNINUMBR,BRSERTYP,DEPSUMBR,NAMEFULL,ADDRESBR,CITYBR,"
                      "STALPBR,ZIPBR,SIMS_LATITUDE,SIMS_LONGITUDE,NAMEBR,"
                      "SIMS_ESTABLISHED_DATE,CNTYNAMB,ASSET,DENOVO,SPECGRP",
            "limit": 10_000,
            "offset": 0,
            "format": "json",
        }
        all_records: list[dict] = []
        while True:
            try:
                resp = requests.get(self.BASE_URL, params=params, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                if not data["data"]:
                    break
                all_records.extend(item["data"] for item in data["data"])
                if len(data["data"]) < params["limit"]:
                    break
                params["offset"] += params["limit"]
                time.sleep(0.2)
            except Exception:
                logger.error("National SOD fetch failed; incomplete response discarded")
                return _with_sod_age(stale_cache(cache_key)) if use_cache else pd.DataFrame()

        if not all_records:
            return _with_sod_age(stale_cache(cache_key)) if use_cache else pd.DataFrame()

        df = pd.DataFrame(all_records)
        df = df.rename(columns={
            "UNINUMBR": "office_number", "NAMEBR": "branch_name",
            "ADDRESBR": "address", "CITYBR": "city", "STALPBR": "state_abbr",
            "ZIPBR": "zip_code", "SIMS_LATITUDE": "latitude", "SIMS_LONGITUDE": "longitude",
            "DEPSUMBR": "deposits_thousands", "NAMEFULL": "institution_name",
            "CERT": "cert", "YEAR": "year",
            "SIMS_ESTABLISHED_DATE": "established_date",
            "CNTYNAMB": "county", "BRSERTYP": "service_type",
            "ASSET": "bank_assets", "DENOVO": "is_denovo",
            "SPECGRP": "specialization_group",
        })
        df["deposits"] = pd.to_numeric(df["deposits_thousands"], errors="coerce") * 1000
        df["deposits_millions"] = df["deposits"] / 1e6
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["established_date"] = pd.to_datetime(df["established_date"], errors="coerce")
        df["branch_age_years"] = pd.to_numeric(df["year"], errors="coerce") - df["established_date"].dt.year
        df["year_opened"] = df["established_date"].dt.year
        df["service_type"] = pd.to_numeric(df["service_type"], errors="coerce")
        df["is_denovo"] = pd.to_numeric(df["is_denovo"], errors="coerce")
        df["office_number"] = pd.to_numeric(df["office_number"], errors="coerce")
        df["cert"] = df["cert"].astype(str)

        df = _normalize_object_columns(df)
        if use_cache:
            cache_put(cache_key, df)
        return df

    def get_multi_year_sod(
        self,
        state_name: str,
        years: Optional[List[int]] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Load SOD for multiple years (for ramp-up curve fitting)."""
        if years is None:
            latest = int(get_release("fdic")["year"])
            years = list(range(latest, latest - 5, -1))
        frames = []
        for yr in years:
            df = self.get_state_sod(state_name, yr, use_cache)
            if not df.empty:
                frames.append(df)
        if not frames:
            return pd.DataFrame()
        result = pd.concat(frames, ignore_index=True)
        result.attrs["delivery"] = "stale fallback" if any(f.attrs.get("delivery") == "stale fallback" for f in frames) else "loaded"
        dates = [f.attrs["retrieved_at"] for f in frames if f.attrs.get("retrieved_at")]
        if dates:
            result.attrs["retrieved_at"] = min(dates)
        return result


def apply_sod_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Standard cleaning filters for SOD data."""
    if df.empty:
        return df
    out = df.copy()
    # Full-service only
    out = out[out["service_type"].isin([11, 12])]
    # Non-denovo
    if "is_denovo" in out.columns:
        out = out[out["is_denovo"] == 0]
    # Exclude credit-card banks
    if "specialization_group" in out.columns:
        sg = pd.to_numeric(out["specialization_group"], errors="coerce")
        out = out[sg.isin([0, 1, 2, 4, 5, 6, 7, 8, 9])]
    # Cap outlier deposits
    out = out[out["deposits"] < 500_000_000]
    return out


def detect_denovo_openings(
    sod_df: pd.DataFrame,
    min_year: int = 2018,
    max_first_year_deposits: float = 25_000_000,
) -> pd.DataFrame:
    """Identify likely de novo branch openings from SOD data.

    Heuristics:
      - Branch established after min_year
      - NOT flagged bulk-acquisition (many branches opened same date by same bank)
      - First-year deposits below threshold
    """
    if sod_df.empty:
        return pd.DataFrame()

    df = sod_df.copy()
    df["year_opened"] = pd.to_numeric(df["year_opened"], errors="coerce")
    recent = df[df["year_opened"] >= min_year].copy()
    if recent.empty:
        return pd.DataFrame()

    # Exclude bulk openings (>5 branches same bank, same year_opened)
    bulk = recent.groupby(["institution_name", "year_opened"]).size().reset_index(name="n")
    bulk_keys = bulk[bulk["n"] > 5][["institution_name", "year_opened"]]
    if not bulk_keys.empty:
        recent = recent.merge(bulk_keys, on=["institution_name", "year_opened"], how="left", indicator=True)
        recent = recent[recent["_merge"] == "left_only"].drop(columns=["_merge"])

    # Deposits cap for first-year
    if max_first_year_deposits:
        recent = recent[recent["deposits"] <= max_first_year_deposits]

    recent["is_denovo_detected"] = True
    return recent
