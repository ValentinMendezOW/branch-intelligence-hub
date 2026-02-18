"""Canonical data models shared across all four capabilities."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import datetime


@dataclass
class Branch:
    """A physical bank branch."""
    branch_id: str
    institution_name: str
    branch_name: str
    latitude: float
    longitude: float
    city: str
    state_abbr: str
    county: str
    zip_code: str
    deposits: float = 0.0  # dollars
    established_date: Optional[datetime.date] = None
    service_type: Optional[str] = None  # full-service, in-store, etc.
    cbsa_code: Optional[str] = None
    cbsa_name: Optional[str] = None
    cert: Optional[int] = None
    is_denovo: bool = False
    h3_index: Optional[str] = None  # H3 resolution-7 cell

    @property
    def age_years(self) -> Optional[float]:
        if self.established_date is None:
            return None
        return (datetime.date.today() - self.established_date).days / 365.25


@dataclass
class Market:
    """An MSA or custom market grouping."""
    market_id: str
    name: str
    state_fips: str
    cbsa_code: Optional[str] = None
    counties: list[str] = field(default_factory=list)
    population: float = 0.0
    median_income: float = 0.0
    total_deposits: float = 0.0
    branch_count: int = 0
    hhi: float = 0.0


@dataclass
class TradeArea:
    """A trade area around a branch or candidate site."""
    center_lat: float
    center_lon: float
    radius_miles: float  # fallback haversine radius
    drive_time_minutes: Optional[int] = None
    population: float = 0.0
    households: float = 0.0
    median_income: float = 0.0
    competitor_branches: int = 0
    own_branches: int = 0


@dataclass
class SiteCandidate:
    """A potential site for a new branch."""
    candidate_id: str
    latitude: float
    longitude: float
    h3_index: Optional[str] = None
    # Trade area features
    ta_population: float = 0.0
    ta_households: float = 0.0
    ta_median_income: float = 0.0
    ta_competitor_count: int = 0
    ta_hhi: float = 0.0
    # Scoring
    expected_deposits_yr5: float = 0.0
    cannibalization: float = 0.0
    net_incremental: float = 0.0
    rank: int = 0
    top_drivers: list[str] = field(default_factory=list)


@dataclass
class Scenario:
    """A what-if scenario for brownfield optimisation."""
    scenario_id: str
    name: str
    actions: list[dict] = field(default_factory=list)  # [{branch_id, action, ...}]
    cost_savings: float = 0.0
    deposits_at_risk: float = 0.0
    deposits_retained: float = 0.0
    coverage_delta: float = 0.0


@dataclass
class Competitor:
    """Aggregated competitor info in a trade area / market."""
    institution_name: str
    branch_count: int = 0
    total_deposits: float = 0.0
    market_share_pct: float = 0.0
