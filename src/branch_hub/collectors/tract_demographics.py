"""Tract-level demographic loader with year-aware county/tract snapshots.

Source: ad-hoc local census tract dataset (wide yearly columns).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from branch_hub.utils.caching import cache_get, cache_put

logger = logging.getLogger(__name__)

_HUB_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRACT_DEMO_PATH = _HUB_ROOT / "data" / "260218_US_Demographic_Data_Census_Tract_v1.csv"


def _clean_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).replace({"NA": np.nan, "nan": np.nan, "": np.nan}),
        errors="coerce",
    )


def _extract_id(val: str, n_digits: int) -> str:
    if pd.isna(val):
        return ""
    m = re.search(rf"(\d{{{n_digits}}})", str(val))
    return m.group(1) if m else ""


class TractDemographicsCollector:
    """Time-aware demographic provider for county/tract level feature snapshots."""

    def __init__(self, csv_path: Optional[str] = None):
        self.csv_path = Path(csv_path) if csv_path else DEFAULT_TRACT_DEMO_PATH

    def _column_mapping(self, cols: list[str]) -> dict[str, dict[int, str]]:
        """Map metric -> year -> best column name.

        Handles duplicate 2020 columns by preferring non-base-year naming.
        """
        metric_keys = {
            "population": "population",
            "average household income": "avg_income",
            "median household income": "median_income",
        }
        mapping: dict[str, dict[int, tuple[int, str]]] = {"population": {}, "avg_income": {}, "median_income": {}}

        for col in cols:
            c = str(col).strip()
            lower = c.lower()
            year_match = re.search(r"(20\d{2})", c)
            if not year_match:
                continue
            year = int(year_match.group(1))

            metric_name = None
            for k, m in metric_keys.items():
                if k in lower:
                    metric_name = m
                    break
            if not metric_name:
                continue

            # Prefer "plain year" columns over "(2010 Base Year)" variants.
            priority = 2
            if "(2010 base year)" in lower:
                priority = 1
            if "proj" in lower:
                priority = 3

            current = mapping[metric_name].get(year)
            if current is None or priority >= current[0]:
                mapping[metric_name][year] = (priority, c)

        final: dict[str, dict[int, str]] = {"population": {}, "avg_income": {}, "median_income": {}}
        for metric, year_map in mapping.items():
            for yr, (_, col) in year_map.items():
                final[metric][yr] = col
        return final

    def load_long(self, use_cache: bool = True) -> pd.DataFrame:
        """Load tract demographics in long format."""
        if not self.csv_path.exists():
            logger.warning("Tract demographics file not found: %s", self.csv_path)
            return pd.DataFrame()

        cache_key = f"tract_demo_long_v3_{self.csv_path.name}_{int(self.csv_path.stat().st_mtime)}"
        if use_cache:
            cached = cache_get(cache_key)
            if cached is not None:
                return cached

        raw = pd.read_csv(self.csv_path, dtype=str, encoding="utf-8-sig")
        raw_cols = [c.strip() for c in raw.columns]
        raw.columns = raw_cols
        colmap = self._column_mapping(raw_cols)

        base_cols = {
            "state_abbr": next((c for c in raw_cols if c.lower().replace(" ", "") == "state_id"), "State _ID"),
            "state_name": next((c for c in raw_cols if c.lower() == "state_name"), "State_Name"),
            "county_id": next((c for c in raw_cols if c.lower().replace(" ", "") == "county_id"), "County_ID"),
            "county_name": next((c for c in raw_cols if c.lower().replace(" ", "") == "county_name"), "County _Name"),
            "tract_name": next((c for c in raw_cols if c.lower() == "census_tract_name"), "Census_Tract_Name"),
            "tract_id": next((c for c in raw_cols if c.lower() == "census_tract_id"), "Census_Tract_ID"),
        }

        years = sorted(
            set(colmap["population"].keys()) | set(colmap["avg_income"].keys()) | set(colmap["median_income"].keys())
        )
        frames = []
        for yr in years:
            pop_col = colmap["population"].get(yr)
            avg_col = colmap["avg_income"].get(yr)
            med_col = colmap["median_income"].get(yr)
            take_cols = [base_cols["state_abbr"], base_cols["state_name"], base_cols["county_id"], base_cols["county_name"], base_cols["tract_name"], base_cols["tract_id"]]
            take_cols += [c for c in [pop_col, avg_col, med_col] if c is not None]

            sub = raw[take_cols].copy()
            sub = sub.rename(
                columns={
                    base_cols["state_abbr"]: "state_abbr",
                    base_cols["state_name"]: "state_name",
                    base_cols["county_id"]: "county_id",
                    base_cols["county_name"]: "county_name",
                    base_cols["tract_name"]: "tract_name",
                    base_cols["tract_id"]: "tract_id",
                    pop_col: "population",
                    avg_col: "avg_household_income",
                    med_col: "median_household_income",
                }
            )
            if "population" not in sub.columns:
                sub["population"] = np.nan
            if "avg_household_income" not in sub.columns:
                sub["avg_household_income"] = np.nan
            if "median_household_income" not in sub.columns:
                sub["median_household_income"] = np.nan

            # Fill from alternate same-year columns when primary selected column has NA.
            def _fill_from_alternates(current: pd.Series, metric_token: str, selected: Optional[str]) -> pd.Series:
                out = current.copy()
                cur_txt = out.astype(str).str.strip().str.upper()
                out = out.where(~cur_txt.isin(["NA", "NAN", ""]))
                alt_cols = [
                    c for c in raw_cols
                    if c != selected and str(yr) in c and metric_token in c.lower()
                ]
                for alt in alt_cols:
                    candidate = raw[alt].copy()
                    cand_txt = candidate.astype(str).str.strip().str.upper()
                    candidate = candidate.where(~cand_txt.isin(["NA", "NAN", ""]))
                    out = out.fillna(candidate)
                return out

            sub["population"] = _fill_from_alternates(sub["population"], "population", pop_col)
            sub["avg_household_income"] = _fill_from_alternates(sub["avg_household_income"], "average household income", avg_col)
            sub["median_household_income"] = _fill_from_alternates(sub["median_household_income"], "median household income", med_col)

            sub["year"] = int(yr)
            sub["is_projected"] = bool(yr >= 2027)
            frames.append(sub)

        if not frames:
            return pd.DataFrame()

        long_df = pd.concat(frames, ignore_index=True)
        long_df["state_abbr"] = long_df["state_abbr"].astype(str).str.strip().str.upper()
        long_df["state_name"] = long_df["state_name"].astype(str).str.strip()
        long_df["county_name"] = long_df["county_name"].astype(str).str.strip()
        long_df["tract_name"] = long_df["tract_name"].astype(str).str.strip()
        long_df["county_fips"] = long_df["county_id"].apply(lambda x: _extract_id(x, 5))
        long_df["tract_fips"] = long_df["tract_id"].apply(lambda x: _extract_id(x, 11))

        for c in ["population", "avg_household_income", "median_household_income"]:
            long_df[c] = _clean_num(long_df[c])

        long_df = long_df[
            [
                "state_abbr",
                "state_name",
                "county_fips",
                "county_name",
                "tract_fips",
                "tract_name",
                "year",
                "is_projected",
                "population",
                "avg_household_income",
                "median_household_income",
            ]
        ].copy()

        if use_cache:
            cache_put(cache_key, long_df)
        return long_df

    def _filter_state(self, df: pd.DataFrame, state_name_or_abbr: str) -> pd.DataFrame:
        if df.empty:
            return df
        key = (state_name_or_abbr or "").strip().upper()
        if not key:
            return df
        return df[(df["state_abbr"].str.upper() == key) | (df["state_name"].str.upper() == key)].copy()

    def get_state_tract_year(self, state_name_or_abbr: str, year: int) -> pd.DataFrame:
        df = self._filter_state(self.load_long(), state_name_or_abbr)
        if df.empty:
            return df
        yr = int(year)
        out = df[df["year"] == yr].copy()
        if out.empty:
            # nearest available year fallback
            years = sorted(df["year"].dropna().unique().tolist())
            if years:
                nearest = min(years, key=lambda x: abs(int(x) - yr))
                out = df[df["year"] == nearest].copy()
        return out

    def get_state_county_panel(self, state_name_or_abbr: str) -> pd.DataFrame:
        df = self._filter_state(self.load_long(), state_name_or_abbr)
        if df.empty:
            return pd.DataFrame()

        def _wavg(v: pd.Series, w: pd.Series) -> float:
            mask = v.notna() & w.notna() & (w > 0)
            if not mask.any():
                return np.nan
            return float(np.average(v[mask], weights=w[mask]))

        grouped = []
        for (state_abbr, state_name, county_fips, county_name, year, is_projected), g in df.groupby(
            ["state_abbr", "state_name", "county_fips", "county_name", "year", "is_projected"], dropna=False
        ):
            pop = float(g["population"].sum(skipna=True))
            grouped.append(
                {
                    "state_abbr": state_abbr,
                    "state_name": state_name,
                    "county_fips": county_fips,
                    "county_name": county_name,
                    "year": int(year),
                    "is_projected": bool(is_projected),
                    "population": pop,
                    "avg_household_income": _wavg(g["avg_household_income"], g["population"]),
                    "median_household_income": _wavg(g["median_household_income"], g["population"]),
                }
            )
        panel = pd.DataFrame(grouped)
        if panel.empty:
            return panel

        panel = panel.sort_values(["county_fips", "year"]).reset_index(drop=True)
        for metric in ["population", "avg_household_income", "median_household_income"]:
            panel[f"{metric}_growth_1y"] = panel.groupby("county_fips")[metric].pct_change(fill_method=None)
            panel[f"{metric}_growth_3y"] = panel.groupby("county_fips")[metric].pct_change(3, fill_method=None)
        panel = panel.replace([np.inf, -np.inf], np.nan)
        return panel

    def get_state_county_demographics(self, state_name_or_abbr: str, year: int) -> pd.DataFrame:
        panel = self.get_state_county_panel(state_name_or_abbr)
        if panel.empty:
            return panel
        yr = int(year)
        out = panel[panel["year"] == yr].copy()
        if out.empty:
            years = sorted(panel["year"].dropna().unique().tolist())
            if years:
                nearest = min(years, key=lambda x: abs(int(x) - yr))
                out = panel[panel["year"] == nearest].copy()

        if out.empty:
            return out

        out["county_clean"] = out["county_name"].astype(str).str.strip().str.upper()
        out["NAME"] = out["county_name"].astype(str).str.strip() + " County, " + out["state_name"].astype(str)
        out = out.rename(
            columns={
                "median_household_income": "median_income",
            }
        )
        return out

    def _lookup_census_geography(self, latitude: float, longitude: float) -> pd.DataFrame:
        lat = float(latitude)
        lon = float(longitude)
        cache_key = f"census_geo_rev_{lat:.6f}_{lon:.6f}"
        cached = cache_get(cache_key)
        if cached is not None:
            return cached

        url = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
        params = {
            "x": lon,
            "y": lat,
            "benchmark": "Public_AR_Current",
            "vintage": "Current_Current",
            "format": "json",
        }
        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            geos = payload.get("result", {}).get("geographies", {})
            tract = (geos.get("Census Tracts") or [{}])[0]
            county = (geos.get("Counties") or [{}])[0]
            row = pd.DataFrame(
                [
                    {
                        "latitude": lat,
                        "longitude": lon,
                        "tract_fips": str(tract.get("GEOID", "") or ""),
                        "county_fips": str(county.get("GEOID", "") or ""),
                    }
                ]
            )
            cache_put(cache_key, row)
            return row
        except Exception as exc:
            logger.warning("Census reverse geocoder failed for (%s,%s): %s", lat, lon, exc)
            return pd.DataFrame([{"latitude": lat, "longitude": lon, "tract_fips": "", "county_fips": ""}])

    def assign_points_to_census(
        self,
        points_df: pd.DataFrame,
        lat_col: str = "latitude",
        lon_col: str = "longitude",
    ) -> pd.DataFrame:
        """Attach tract/county FIPS for each point using Census reverse geocoder."""
        if points_df.empty or lat_col not in points_df.columns or lon_col not in points_df.columns:
            return points_df.copy()

        points = points_df.copy()
        points = points.reset_index(drop=True)
        if points.empty:
            return points

        geos = []
        for _, row in points[[lat_col, lon_col]].dropna().drop_duplicates().iterrows():
            geo = self._lookup_census_geography(row[lat_col], row[lon_col])
            geos.append(geo)
        geo_df = pd.concat(geos, ignore_index=True) if geos else pd.DataFrame(columns=["latitude", "longitude", "tract_fips", "county_fips"])
        merged = points.merge(
            geo_df,
            left_on=[lat_col, lon_col],
            right_on=["latitude", "longitude"],
            how="left",
            suffixes=("", "_geo"),
        )
        for col in ["tract_fips", "county_fips"]:
            if col not in merged.columns:
                merged[col] = ""
            merged[col] = merged[col].fillna("").astype(str)
        drop_cols = [c for c in ["latitude_geo", "longitude_geo"] if c in merged.columns]
        if drop_cols:
            merged = merged.drop(columns=drop_cols)
        return merged
