"""Regression coverage for release selection, vintage labels and safe refreshes."""

import os
import time
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from branch_hub.collectors import bea, census, fdic, releases
from branch_hub.utils import caching
from branch_hub.utils.data_notes import source_notes


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(caching, "CACHE_DIR", tmp_path)


def response(payload):
    result = Mock()
    result.json.return_value = payload
    return result


def test_expired_cache_is_only_used_as_explicit_fallback():
    caching.cache_put("x", pd.DataFrame({"value": [10]}))
    original_time = caching.cache_get("x").attrs["retrieved_at"]
    old = time.time() - 2 * caching.SOURCE_CACHE_TTL
    os.utime(caching._cache_path("x"), (old, old))
    assert caching.cache_get("x", max_age_seconds=caching.SOURCE_CACHE_TTL) is None
    fallback = caching.stale_cache("x")
    assert fallback.iloc[0]["value"] == 10
    assert fallback.attrs["delivery"] == "stale fallback"
    assert fallback.attrs["retrieved_at"] == original_time


def test_discover_fdic_release_and_keep_unverified_last_known_on_outage(monkeypatch):
    get = Mock(return_value=response({"data": [{"data": {"YEAR": 2025}}]}))
    monkeypatch.setattr(releases.requests, "get", get)
    assert releases.get_release("fdic")["year"] == 2025
    assert get.call_args.kwargs["params"]["sort_order"] == "DESC"
    old = time.time() - 2 * caching.SOURCE_CACHE_TTL
    os.utime(caching._cache_path("published_release_v1_fdic"), (old, old))
    get.side_effect = requests.Timeout()
    release = releases.get_release("fdic")
    assert release["year"] == 2025
    assert not release["verified"]


def test_census_discovery_uses_five_year_not_newer_one_year_dataset(monkeypatch):
    monkeypatch.setattr(releases.requests, "get", Mock(return_value=response({"dataset": [
        {"c_dataset": ["acs", "acs5"], "c_vintage": 2023},
        {"c_dataset": ["acs", "acs5"], "c_vintage": 2024},
        {"c_dataset": ["acs", "acs1"], "c_vintage": 2025},
    ]})))
    assert releases.get_release("census")["year"] == 2024


def test_historical_census_request_keeps_explicit_year(monkeypatch):
    def get(url, params, **kwargs):
        assert "/2020/acs/acs5" in url
        columns = params["get"].split(",") + ["state", "county"]
        row = ["Test County, New Jersey"] + ["100"] * (len(columns) - 3) + ["34", "001"]
        return response([columns, row])
    monkeypatch.setattr(census.requests, "get", get)
    monkeypatch.setattr(census, "get_release", Mock(side_effect=AssertionError("Do not replace an explicit vintage")))
    df = census.CensusCollector("").get_county_demographics("34", year=2020)
    assert df["census_year"].tolist() == [2020]


def test_bea_keeps_latest_year_once_per_county_and_converts_units(monkeypatch):
    records = [
        {"GeoFips": "34001", "GeoName": "Atlantic", "DataValue": "15,115,117", "TimePeriod": "2024", "UNIT_MULT": "3", "CL_UNIT": "Thousands of chained 2017 dollars"},
        {"GeoFips": "34001", "GeoName": "Atlantic", "DataValue": "14,864,976", "TimePeriod": "2023", "UNIT_MULT": "3", "CL_UNIT": "Thousands of chained 2017 dollars"},
    ]
    get = Mock(return_value=response({"BEAAPI": {"Results": {"Data": records}}}))
    monkeypatch.setattr(bea.requests, "get", get)
    df = bea.BEACollector("test").get_county_gdp("34")
    assert get.call_args.kwargs["params"]["Year"] == "LAST5"
    assert len(df) == 1
    assert df.iloc[0]["gdp_year"] == 2024
    assert df.iloc[0]["gdp_millions"] == pytest.approx(15115.117)


def test_sod_age_is_at_observation_year_and_cached_data_is_corrected(monkeypatch):
    record = {"YEAR": 2020, "CERT": 1, "UNINUMBR": 2, "BRSERTYP": 11,
              "DEPSUMBR": 10000, "NAMEFULL": "Bank", "ADDRESBR": "1 Main",
              "CITYBR": "City", "STALPBR": "NJ", "ZIPBR": "00000",
              "SIMS_LATITUDE": 40, "SIMS_LONGITUDE": -74, "NAMEBR": "Branch",
              "SIMS_ESTABLISHED_DATE": "2010-01-01", "CNTYNAMB": "Test", "DENOVO": 0}
    monkeypatch.setattr(fdic.requests, "get", Mock(return_value=response({"data": [{"data": record}]})))
    df = fdic.FDICSODCollector().get_state_sod("New Jersey", year=2020)
    assert df["branch_age_years"].tolist() == [10]
    df["branch_age_years"] = 99
    caching.cache_put("fdic_sod_New Jersey_2020", df)
    assert fdic.FDICSODCollector().get_state_sod("New Jersey", year=2020)["branch_age_years"].tolist() == [10]


def test_partial_fdic_download_does_not_replace_complete_cache(monkeypatch):
    original = pd.DataFrame({"year": [2020], "year_opened": [2000], "deposits": [50]})
    caching.cache_put("fdic_sod_New Jersey_2020", original)
    old = time.time() - 2 * caching.SOURCE_CACHE_TTL
    os.utime(caching._cache_path("fdic_sod_New Jersey_2020"), (old, old))
    get = Mock(side_effect=[response({"data": [{"data": {"YEAR": 2020}}] * 10000}), requests.Timeout()])
    monkeypatch.setattr(fdic.requests, "get", get)
    monkeypatch.setattr(fdic.time, "sleep", lambda seconds: None)
    result = fdic.FDICSODCollector().get_state_sod("New Jersey", year=2020)
    assert len(result) == 1
    assert result.iloc[0]["deposits"] == 50
    assert result.attrs["delivery"] == "stale fallback"


def test_footnote_separates_reporting_period_retrieval_and_outage():
    df = pd.DataFrame({"year": [2020], "deposits": [10]})
    df.attrs.update(retrieved_at="2026-10-06T01:00:00+00:00", delivery="stale fallback")
    notes = source_notes({"sod": df, "demographics": pd.DataFrame({"census_year": [2024]}),
                          "releases": {"fdic": {"year": 2026, "verified": False}}})
    assert notes.iloc[0]["Reporting period"] == "2020 (June 30)"
    assert notes.iloc[0]["Retrieved (UTC)"] == "2026-10-06 01:00"
    assert "stale fallback" in notes.iloc[0]["Status"]
    assert "not verified" in notes.iloc[0]["Status"]
    assert notes.iloc[1]["Reporting period"] == "2020-2024 pooled estimates"


def test_empty_source_is_never_described_as_latest():
    notes = source_notes({"sod": pd.DataFrame(), "releases": {"fdic": {"year": 2026, "verified": True}}})
    assert notes.iloc[0]["Reporting period"] == "Unavailable"
    assert notes.iloc[0]["Status"] == "Unavailable"
