# Branch Intelligence Hub

Integrated branch network strategy platform with four core capabilities:

1. **Greenfield Model** — Recommend new branch locations + backtest against actual openings
2. **Brownfield Model** — Close / relocate / reformat recommendations with scenario modelling
3. **De Novo Forecast** — Predict 5-year deposit trajectory for a proposed location
4. **Performance Clusters** — Market-adjusted baselines + geographic cluster analysis

## Quick Start

```bash
# 1. Install (from this directory)
pip install -e ".[dev]"

# 2. Configure API keys
cp .env.example .env
# Edit .env with your Census / BEA / ORS keys

# 3. Run the Streamlit Hub
streamlit run app/Hub.py

# 4. Run unit tests
pytest tests/ -v

# 5. Run CLI scripts
python scripts/build_features.py --state "New Jersey" --bank "JPMorgan Chase Bank"
python scripts/train_models.py --state "New Jersey" --bank "JPMorgan Chase Bank"
python scripts/run_backtests.py --state "New Jersey" --bank "JPMorgan Chase Bank" --lookback 2
```

## API Keys Required

| Key | Required | Source |
|-----|----------|--------|
| Census API Key | Recommended (higher quota) | https://api.census.gov/data/key_signup.html |
| BEA API Key | Optional | https://apps.bea.gov/api/signup/ |
| OpenRouteService | Optional | https://openrouteservice.org/dev/#/signup |

In Streamlit Cloud, configure `CENSUS_API_KEY`, `BEA_API_KEY`, and `ORS_API_KEY`
as application secrets. They apply to all visitors; visitors do not need to enter
their own keys. Credentials authorize requests but do not determine data vintages.

## Repo Structure

```
branch_intelligence_hub/
├── app/                          # Streamlit multi-page Hub
│   ├── Hub.py                    # Main entry point
│   ├── shared_components.py      # Shared sidebar, data loading, source notes
│   ├── ui_theme.py               # Shared visual and chart styling
│   └── pages/
│       ├── 01_Market_Overview.py
│       ├── 02_Greenfield_Openings.py
│       ├── 03_Brownfield_Closings.py
│       ├── 04_DeNovo_Forecast.py
│       └── 05_Performance_Clusters.py
├── src/branch_hub/               # Core Python package
│   ├── collectors/               # FDIC, Census, BEA data fetchers
│   ├── schemas/                  # Canonical data models (Branch, Market, etc.)
│   ├── geo/                      # H3 grid, haversine, trade areas
│   ├── features/                 # Feature engineering
│   ├── models/                   # Greenfield, Brownfield, DeNovo, Performance
│   ├── backtests/                # Backtest runners
│   ├── optimizers/               # Huff gravity, greedy MCLP
│   └── utils/                    # Config, caching, evaluation metrics
├── scripts/                      # CLI scripts for batch processing
├── tests/                        # Unit tests (pytest)
├── data/cache/                   # Local parquet cache
├── pyproject.toml                # Package config + dependencies
├── .env.example                  # Template for API keys
└── README.md
```

## Data Sources

- **FDIC Locations API** — Branch locations, attributes, established dates
- **FDIC Summary of Deposits (SOD)** — Latest published June 30 deposit snapshot, discovered from the API
- **Census ACS 5-Year** — Latest published five-year estimates, discovered from the Census catalog
- **BEA Regional Data** — Latest county GDP year, in millions of chained dollars (base year retained in metadata)
- **Zillow ZHVI** — Latest month in the public county home-value file
- **Supplied tract demographics** — 2016-2026 historical/estimate series and a 2031 projection; local file, not API-refreshed
- **OpenRouteService** — Drive-time isochrones (optional; falls back to haversine)

The sidebar's collapsed **Data sources & freshness** note shows actual reporting
periods, retrieval times, cache/fallback status, missing historical years and
county-matching gaps. Release discovery and source caches expire after 24 hours;
Streamlit's in-memory caches can add up to two hours (six for national loads).
Click **Load Data** to update an existing session. Failed requests can retain the
last complete response, explicitly labeled as an older fallback.

**Data period** defaults to the latest deposit snapshot and can select an older
year. **Load historical SOD** has a separate range, from 1994 through the latest
published year. Explicit historical requests keep their requested years, and
branch ages are calculated at the deposit observation year. Choosing an older
deposit year does not rewind current locations, ACS or GDP; temporal De Novo
models separately control their demographic feature year.

## How Each Capability Works

### 1. Greenfield (New Openings)

- **Candidate generation**: H3 grid covering the target area, filtered by demand thresholds and minimum distance from existing own branches
- **Feature extraction**: Trade-area population, income, competitor density, HHI, distance-weighted intensity
- **Scoring**: GBM predicts log(yr-5 deposits) from trade-area features
- **Cannibalization**: Huff/gravity model estimates deposit cannibalisation from own network
- **Output**: Ranked candidates by net incremental deposits + map + feature drivers

**Backtest**: Freeze data as of N years ago, train model, generate top-N recs, compare against actual openings. Metrics: hit-rate@N, recall, lift vs random.

### 2. Brownfield (Closings / Relocations)

- **Value score**: Market-adjusted deposit residual (actual vs expected from linear baseline)
- **Coverage importance**: Trade-area population served
- **Overlap score**: Proximity to other own branches
- **Actions**: Close (low value + low coverage + high overlap), Relocate (good value + high overlap), Reformat (low value + high coverage), Keep
- **Scenario modeling**: Compare baseline vs overridden action sets with cost/retention estimates

### 3. De Novo Forecast

- **Steady-state model**: GBM predicts yr-5 deposits from site features (trained on mature branches)
- **Ramp-up curve**: Fraction of steady state by year, calibrated from detected de novo openings
- **Uncertainty**: P10/P50/P90 bands from training residual standard deviation
- **Cannibalization**: Huff model for gross vs net
- **Comparables**: Nearest mature branches as reference points

**Backtest**: Predict deposits for historical de novo openings, compare actual vs predicted at year 1/2. Metrics: MAPE, MAE, bias.

### 4. Performance Clusters

- **Market baseline**: Linear regression: expected deposits = f(trade-area demographics, competition, age)
- **Residual**: Actual - expected = execution signal
- **Clustering**: DBSCAN on haversine distance matrix
- **Cluster roles**: Redundant (tight + overlapping), Defend (strong), At Risk (weak), Hold
- **Market posture**: Grow / Defend / Hold / Optimize / Exit

## Known Limitations

1. **Distance vs drive-time**: All distance calculations use haversine (straight-line) unless an OpenRouteService API key is provided for isochrone-based trade areas.
2. **Trade areas**: Circular approximation at configurable radius. Real trade areas are irregular.
3. **De novo detection**: Heuristic-based — excludes bulk acquisitions (>5 same-date openings) and high first-year deposits. May miss some true de novos or include some acquisitions.
4. **Models are cross-sectional**: GBM trained on current snapshot. Not causal. Predictions are directional.
5. **Cannibalization**: Simplified Huff model with single distance-decay parameter. Real customer behaviour depends on brand, format, products, etc.
6. **Internal data not included**: Models use only public data (FDIC + Census). Adding internal KPIs (sales, accounts, costs) would significantly improve brownfield and performance models.
7. **Census data is county-level**: For greenfield candidate scoring, county-level demographics are a rough proxy for trade-area demographics. Tract-level would be more accurate.

## Demo Script (Executive Walkthrough)

1. **Hub page**: Load New Jersey + JPMorgan Chase. See 4,500+ branches, top bank bar chart.
2. **Market Overview**: County demographics, branch map, HHI concentration by county.
3. **Greenfield**: Train model (R² ~0.4-0.6), generate candidates in North NJ, see top-20 ranked sites on map. Run backtest: "2 years ago, where would the model have recommended? Did Chase actually open there?"
4. **Brownfield**: Run analysis to see which Chase branches score as Close/Relocate/Reformat. Toggle scenario overrides and see impact on deposits at risk.
5. **De Novo**: Enter lat/lon for a proposed site (e.g., 40.75, -74.03). See 5-year trajectory with P10-P90 bands, top drivers, comparable branches. Run backtest to see prediction accuracy on historical openings.
6. **Performance**: See market-adjusted residuals (who's outperforming?), DBSCAN clusters on map, cluster roles and recommendations, overall market posture.
