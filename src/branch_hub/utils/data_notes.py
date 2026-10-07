"""Reporting periods and retrieval status derived from the data in use."""

import pandas as pd


def reported_period(df: pd.DataFrame, column: str) -> str:
    if df.empty or column not in df:
        return "Unavailable"
    values = sorted(pd.to_numeric(df[column], errors="coerce").dropna().astype(int).unique())
    if not values:
        return "Unknown"
    return str(values[0]) if len(values) == 1 else f"{values[0]}-{values[-1]}"


def source_notes(data: dict) -> pd.DataFrame:
    """Avoid interpreting a retrieval date as a reporting date."""
    rows = []
    specs = [
        ("branches", "FDIC Locations", "Branch locations / institutions", None),
        ("sod", "FDIC Summary of Deposits", "Branch deposits / deposit shares", "year"),
        ("multi_year_sod", "FDIC historical SOD", "Cohorts / historical panels", "year"),
        ("demographics", "Census ACS 5-year", "Population, income, housing, employment, education", "census_year"),
        ("gdp", "BEA county GDP", "Real GDP", "gdp_year"),
        ("zhvi", "Zillow ZHVI", "Home value index", "zhvi_date"),
    ]
    releases = data.get("releases", {})
    for key, name, variables, year_column in specs:
        if key not in data:
            continue
        df = data.get(key, pd.DataFrame())
        status = "Unavailable" if df.empty else df.attrs.get("delivery", "Loaded; retrieval status unknown")
        period = "Unavailable"
        if key == "multi_year_sod" and df.empty and not data.get("history_requested"):
            period = "Not requested"
            status = "Enable Load historical SOD to include a historical panel"
        if not df.empty:
            if key == "branches":
                period = "Current locations snapshot; see retrieval date"
            elif key == "zhvi":
                period = str(df[year_column].max()) if year_column in df else "Unknown"
            else:
                period = reported_period(df, year_column)
                if key == "sod":
                    period += " (June 30)"
                if key == "demographics" and period.isdigit():
                    period = f"{int(period) - 4}-{period} pooled estimates"
            if key == "gdp" and "gdp_units" in df:
                variables += f" ({df['gdp_units'].iloc[0].lower()})"
        source = "fdic" if key == "sod" else "census" if key == "demographics" else None
        release = releases.get(source, {})
        if release and not release.get("verified"):
            status += "; latest release not verified"
        retrieved = pd.to_datetime(df.attrs.get("retrieved_at"), utc=True, errors="coerce")
        rows.append({
            "Source": name,
            "Variables": variables,
            "Reporting period": period,
            "Retrieved (UTC)": retrieved.strftime("%Y-%m-%d %H:%M") if pd.notna(retrieved) else "Unknown",
            "Status": status,
        })
    return pd.DataFrame(rows)
