"""Branch network optimization analysis for MSA-level share strategy."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from branch_hub.geo.distance import haversine_vectorized
from branch_hub.features.feature_builder import clean_county_name


EPS = 1e-6


def _norm_inst(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def _clean_text(value: Any) -> str:
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "<na>"}:
        return ""
    return text


def _clean_msa_name(name: Any, code: Any) -> str:
    nm = _clean_text(name)
    cd = _clean_text(code)
    if nm:
        return nm
    if cd and cd not in {"0", "00000"}:
        return f"CBSA {cd}"
    return "Non-CBSA / Unassigned"


def _build_branch_key(df: pd.DataFrame) -> pd.Series:
    cert = df.get("cert", pd.Series(index=df.index, dtype=object)).astype(str).str.strip()
    office = pd.to_numeric(df.get("office_number", pd.Series(index=df.index, dtype=float)), errors="coerce")
    office_txt = office.astype("Int64").astype(str)

    key = pd.Series(np.nan, index=df.index, dtype=object)
    valid = cert.ne("") & cert.ne("nan") & office.notna()
    key.loc[valid] = cert.loc[valid] + "::" + office_txt.loc[valid]

    missing = key.isna()
    if missing.any():
        fallback = (
            df.get("institution_name", pd.Series(index=df.index, dtype=object)).astype(str).str.upper().str.strip()
            + "::"
            + df.get("branch_name", pd.Series(index=df.index, dtype=object)).astype(str).str.upper().str.strip()
            + "::"
            + df.get("address", pd.Series(index=df.index, dtype=object)).astype(str).str.upper().str.strip()
            + "::"
            + df.get("city", pd.Series(index=df.index, dtype=object)).astype(str).str.upper().str.strip()
        )
        key.loc[missing] = fallback.loc[missing]

    return key


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce")
    w = pd.to_numeric(weights, errors="coerce")
    mask = v.notna() & w.notna() & (w > 0)
    if not mask.any():
        return np.nan
    return float(np.average(v.loc[mask], weights=w.loc[mask]))


def _safe_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    if np.allclose(x, x[0]):
        return 0.0
    try:
        slope = float(np.polyfit(x.astype(float), y.astype(float), 1)[0])
    except Exception:
        slope = 0.0
    if not np.isfinite(slope):
        return 0.0
    return slope


def _safe_cagr(first_val: float, last_val: float, years: float) -> float:
    if years <= 0 or first_val <= 0 or last_val <= 0:
        return 0.0
    try:
        return float((last_val / first_val) ** (1.0 / years) - 1.0)
    except Exception:
        return 0.0


def _prepare_branches_msa_lookup(branches_df: pd.DataFrame) -> pd.DataFrame:
    if branches_df.empty:
        return pd.DataFrame(columns=["cert", "latitude", "longitude", "state_abbr", "county_clean", "msa_name", "cbsa_code"])

    b = branches_df.copy()
    b["cert"] = b.get("cert", pd.Series(index=b.index, dtype=object)).astype(str)
    b["latitude"] = pd.to_numeric(b.get("latitude", pd.Series(index=b.index, dtype=float)), errors="coerce")
    b["longitude"] = pd.to_numeric(b.get("longitude", pd.Series(index=b.index, dtype=float)), errors="coerce")
    b["state_abbr"] = b.get("state_abbr", pd.Series(index=b.index, dtype=object)).astype(str).str.strip().str.upper()
    b["county_clean"] = b.get("county", pd.Series(index=b.index, dtype=object)).apply(clean_county_name)
    b["cbsa_code"] = b.get("cbsa_code", pd.Series(index=b.index, dtype=object)).astype(str).str.strip()

    cbsa_name_raw = b.get("cbsa_name", pd.Series(index=b.index, dtype=object))
    b["msa_name"] = [
        _clean_msa_name(nm, cd)
        for nm, cd in zip(cbsa_name_raw, b["cbsa_code"], strict=False)
    ]

    return b[["cert", "latitude", "longitude", "state_abbr", "county_clean", "msa_name", "cbsa_code"]].copy()


def attach_msa_to_sod(
    sod_df: pd.DataFrame,
    branches_df: pd.DataFrame,
    max_match_miles: float = 0.75,
) -> pd.DataFrame:
    """Attach MSA to SOD rows using cert+spatial matching, then county fallback."""
    if sod_df.empty:
        out = sod_df.copy()
        out["msa_name"] = []
        out["cbsa_code"] = []
        return out

    sod = sod_df.copy()
    sod["cert"] = sod.get("cert", pd.Series(index=sod.index, dtype=object)).astype(str)
    sod["latitude"] = pd.to_numeric(sod.get("latitude", pd.Series(index=sod.index, dtype=float)), errors="coerce")
    sod["longitude"] = pd.to_numeric(sod.get("longitude", pd.Series(index=sod.index, dtype=float)), errors="coerce")
    sod["state_abbr"] = sod.get("state_abbr", pd.Series(index=sod.index, dtype=object)).astype(str).str.strip().str.upper()
    sod["county_clean"] = sod.get("county", pd.Series(index=sod.index, dtype=object)).apply(clean_county_name)

    sod["msa_name"] = ""
    sod["cbsa_code"] = ""

    branch_lookup = _prepare_branches_msa_lookup(branches_df)
    if branch_lookup.empty:
        sod["msa_name"] = "Non-CBSA / Unassigned"
        return sod

    valid_br = branch_lookup.dropna(subset=["latitude", "longitude"]).copy()
    if not valid_br.empty:
        cert_overlap = set(sod["cert"].unique()) & set(valid_br["cert"].unique())
        for cert in cert_overlap:
            s_idx = sod.index[(sod["cert"] == cert) & sod["latitude"].notna() & sod["longitude"].notna()].tolist()
            if not s_idx:
                continue
            b_sub = valid_br[(valid_br["cert"] == cert) & valid_br["msa_name"].astype(str).str.strip().ne("")]
            if b_sub.empty:
                continue
            b_lat = b_sub["latitude"].to_numpy(dtype=float)
            b_lon = b_sub["longitude"].to_numpy(dtype=float)
            b_msa = b_sub["msa_name"].tolist()
            b_code = b_sub["cbsa_code"].tolist()

            for idx in s_idx:
                d = haversine_vectorized(float(sod.at[idx, "latitude"]), float(sod.at[idx, "longitude"]), b_lat, b_lon)
                best = int(np.argmin(d))
                if float(d[best]) <= max_match_miles:
                    sod.at[idx, "msa_name"] = b_msa[best]
                    sod.at[idx, "cbsa_code"] = b_code[best]

    county_mode = (
        branch_lookup[branch_lookup["msa_name"].astype(str).str.strip().ne("")]
        .groupby(["state_abbr", "county_clean", "msa_name", "cbsa_code"]) 
        .size()
        .reset_index(name="n")
        .sort_values(["state_abbr", "county_clean", "n"], ascending=[True, True, False])
        .drop_duplicates(["state_abbr", "county_clean"])
    )
    if not county_mode.empty:
        missing = sod["msa_name"].astype(str).str.strip().eq("")
        if missing.any():
            fill_df = sod.loc[missing, ["state_abbr", "county_clean"]].merge(
                county_mode[["state_abbr", "county_clean", "msa_name", "cbsa_code"]],
                on=["state_abbr", "county_clean"],
                how="left",
            )
            sod.loc[missing, "msa_name"] = fill_df["msa_name"].fillna("").values
            sod.loc[missing, "cbsa_code"] = fill_df["cbsa_code"].fillna("").values

    sod["msa_name"] = [
        _clean_msa_name(nm, cd)
        for nm, cd in zip(sod["msa_name"], sod["cbsa_code"], strict=False)
    ]
    sod["cbsa_code"] = sod["cbsa_code"].replace({"nan": "", "None": ""})

    return sod


def _build_county_year_profiles(
    county_year_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    county_panel_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build county-year population/income profile, using nearest-year panel when available."""
    if county_year_df.empty:
        return pd.DataFrame()

    base = county_year_df[["state_abbr", "county_clean", "year"]].drop_duplicates().copy()

    demos = demographics_df.copy() if demographics_df is not None else pd.DataFrame()
    if not demos.empty:
        demos["county_clean"] = demos.get("NAME", pd.Series(index=demos.index, dtype=object)).apply(clean_county_name)
        demos["population"] = pd.to_numeric(demos.get("population", np.nan), errors="coerce")
        demos["median_income"] = pd.to_numeric(demos.get("median_income", np.nan), errors="coerce")
        demos["county_fips"] = demos.get("county_fips", pd.Series(index=demos.index, dtype=object)).astype(str)
        demos = demos[["county_clean", "population", "median_income", "county_fips"]].drop_duplicates("county_clean")

    panel = county_panel_df.copy() if county_panel_df is not None else pd.DataFrame()
    if not panel.empty:
        panel["county_clean"] = panel.get("county_name", pd.Series(index=panel.index, dtype=object)).apply(clean_county_name)
        panel["year"] = pd.to_numeric(panel.get("year", np.nan), errors="coerce")
        panel["population"] = pd.to_numeric(panel.get("population", np.nan), errors="coerce")
        panel["median_income"] = pd.to_numeric(
            panel.get("median_income", panel.get("median_household_income", np.nan)), errors="coerce"
        )
        panel["pop_growth_1y"] = pd.to_numeric(panel.get("population_growth_1y", np.nan), errors="coerce")
        panel["income_growth_1y"] = pd.to_numeric(
            panel.get("median_income_growth_1y", panel.get("median_household_income_growth_1y", np.nan)), errors="coerce"
        )
        panel["county_fips"] = panel.get("county_fips", pd.Series(index=panel.index, dtype=object)).astype(str)
        panel = panel[[
            "county_clean", "year", "population", "median_income",
            "pop_growth_1y", "income_growth_1y", "county_fips",
        ]].dropna(subset=["county_clean", "year"])

        rows: list[dict[str, Any]] = []
        for year in sorted(base["year"].dropna().astype(int).unique().tolist()):
            tmp = panel.copy()
            tmp["dist"] = (tmp["year"].astype(int) - int(year)).abs()
            nearest = (
                tmp.sort_values(["county_clean", "dist", "year"]) 
                .drop_duplicates("county_clean")
                .drop(columns=["dist"])
            )
            nearest["year"] = int(year)
            rows.append(nearest)

        nearest_panel = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    else:
        nearest_panel = pd.DataFrame()

    out = base.copy()
    if not nearest_panel.empty:
        out = out.merge(
            nearest_panel,
            on=["county_clean", "year"],
            how="left",
            suffixes=("", "_panel"),
        )

    if not demos.empty:
        out = out.merge(demos, on="county_clean", how="left", suffixes=("", "_demo"))

        for col in ["population", "median_income", "county_fips"]:
            demo_col = f"{col}_demo"
            if demo_col in out.columns:
                out[col] = out[col].fillna(out[demo_col])
                out = out.drop(columns=[demo_col])

    if "pop_growth_1y" not in out.columns:
        out["pop_growth_1y"] = np.nan
    if "income_growth_1y" not in out.columns:
        out["income_growth_1y"] = np.nan

    return out


def build_msa_share_panels(
    branches_df: pd.DataFrame,
    sod_df: pd.DataFrame,
    multi_year_sod_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    county_panel_df: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Create institution-year MSA panel with shares and market controls."""
    if sod_df.empty and multi_year_sod_df.empty:
        empty = pd.DataFrame()
        return {
            "panel": empty,
            "market": empty,
            "county_market": empty,
            "county_profiles": empty,
            "msa_controls": empty,
            "sod_enriched": empty,
        }

    sod_source = multi_year_sod_df.copy() if not multi_year_sod_df.empty else sod_df.copy()
    sod_source["year"] = pd.to_numeric(
        sod_source.get("year", pd.Series(index=sod_source.index, dtype=float)).fillna(2024),
        errors="coerce",
    )
    sod_source = sod_source[sod_source["year"].notna()].copy()
    sod_source["year"] = sod_source["year"].astype(int)
    sod_source["deposits"] = pd.to_numeric(sod_source.get("deposits", np.nan), errors="coerce")
    sod_source = sod_source[sod_source["deposits"].fillna(0) > 0].copy()

    sod_enriched = attach_msa_to_sod(sod_source, branches_df)
    sod_enriched["branch_key"] = _build_branch_key(sod_enriched)
    sod_enriched["institution_name"] = sod_enriched["institution_name"].astype(str).str.strip()
    sod_enriched = sod_enriched[sod_enriched["institution_name"].ne("")].copy()

    inst_panel = (
        sod_enriched.groupby(["state_abbr", "msa_name", "cbsa_code", "year", "institution_name"], dropna=False)
        .agg(
            branch_count=("branch_key", "nunique"),
            deposits=("deposits", "sum"),
        )
        .reset_index()
    )

    market = (
        inst_panel.groupby(["state_abbr", "msa_name", "year"], dropna=False)
        .agg(
            total_branches=("branch_count", "sum"),
            total_deposits=("deposits", "sum"),
            num_competitors=("institution_name", "nunique"),
        )
        .reset_index()
    )

    inst_panel = inst_panel.merge(market, on=["state_abbr", "msa_name", "year"], how="left")
    inst_panel["branch_share_pct"] = np.where(
        inst_panel["total_branches"] > 0,
        inst_panel["branch_count"] / inst_panel["total_branches"] * 100.0,
        0.0,
    )
    inst_panel["deposit_share_pct"] = np.where(
        inst_panel["total_deposits"] > 0,
        inst_panel["deposits"] / inst_panel["total_deposits"] * 100.0,
        0.0,
    )
    inst_panel["deposit_rank"] = inst_panel.groupby(["state_abbr", "msa_name", "year"])["deposit_share_pct"].rank(
        method="min", ascending=False
    )

    hhi_df = (
        inst_panel.groupby(["state_abbr", "msa_name", "year"]) ["deposit_share_pct"]
        .apply(lambda s: float((s.astype(float) ** 2).sum()))
        .reset_index(name="hhi")
    )
    market = market.merge(hhi_df, on=["state_abbr", "msa_name", "year"], how="left")
    inst_panel = inst_panel.merge(hhi_df, on=["state_abbr", "msa_name", "year"], how="left")

    county_market = (
        sod_enriched.groupby(["state_abbr", "msa_name", "year", "county", "county_clean"], dropna=False)
        .agg(
            county_branches=("branch_key", "nunique"),
            county_deposits=("deposits", "sum"),
        )
        .reset_index()
    )

    county_profiles = _build_county_year_profiles(county_market, demographics_df, county_panel_df)
    county_market = county_market.merge(
        county_profiles,
        on=["state_abbr", "county_clean", "year"],
        how="left",
        suffixes=("", "_profile"),
    )

    controls_rows: list[dict[str, Any]] = []
    for (state_abbr, msa_name, year), g in county_market.groupby(["state_abbr", "msa_name", "year"], dropna=False):
        controls_rows.append(
            {
                "state_abbr": state_abbr,
                "msa_name": msa_name,
                "year": year,
                "msa_population": float(pd.to_numeric(g["population"], errors="coerce").sum(skipna=True)),
                "msa_median_income": _weighted_mean(g["median_income"], g["population"]),
                "msa_pop_growth_1y": _weighted_mean(g["pop_growth_1y"], g["population"]),
                "msa_income_growth_1y": _weighted_mean(g["income_growth_1y"], g["population"]),
                "county_count": int(g["county_clean"].nunique()),
            }
        )
    msa_controls = pd.DataFrame(controls_rows)

    inst_panel = inst_panel.merge(msa_controls, on=["state_abbr", "msa_name", "year"], how="left")

    return {
        "panel": inst_panel,
        "market": market,
        "county_market": county_market,
        "county_profiles": county_profiles,
        "msa_controls": msa_controls,
        "sod_enriched": sod_enriched,
    }


def fit_s_curve_logit(df: pd.DataFrame) -> dict[str, Any]:
    """Fit logit-linear S-curve: logit(y) = a + b*x, where shares are in [0,1]."""
    if df.empty:
        return {"ok": False, "reason": "No rows"}

    x = pd.to_numeric(df.get("branch_share_pct", np.nan), errors="coerce") / 100.0
    y = pd.to_numeric(df.get("deposit_share_pct", np.nan), errors="coerce") / 100.0
    fit_df = pd.DataFrame({"x": x, "y": y}).dropna()
    fit_df = fit_df[(fit_df["x"] >= 0) & (fit_df["x"] <= 1)]
    fit_df = fit_df[(fit_df["y"] >= 0) & (fit_df["y"] <= 1)]

    if len(fit_df) < 6:
        return {"ok": False, "reason": "Need at least 6 observations", "n_obs": int(len(fit_df))}

    y_clip = fit_df["y"].clip(EPS, 1 - EPS)
    y_logit = np.log(y_clip / (1 - y_clip))

    X = np.column_stack([np.ones(len(fit_df)), fit_df["x"].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(X, y_logit.to_numpy(dtype=float), rcond=None)
    intercept, slope = float(beta[0]), float(beta[1])

    pred = 1.0 / (1.0 + np.exp(-(intercept + slope * fit_df["x"].to_numpy(dtype=float))))
    ss_res = float(np.sum((fit_df["y"].to_numpy(dtype=float) - pred) ** 2))
    ss_tot = float(np.sum((fit_df["y"].to_numpy(dtype=float) - fit_df["y"].mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "ok": True,
        "intercept": intercept,
        "slope": slope,
        "r2": r2,
        "n_obs": int(len(fit_df)),
    }


def predict_deposit_share_from_curve(branch_share_pct: float, curve_fit: dict[str, Any]) -> float:
    if not curve_fit.get("ok"):
        return np.nan
    x = float(branch_share_pct) / 100.0
    x = min(max(x, 0.0), 1.0)
    z = curve_fit["intercept"] + curve_fit["slope"] * x
    y = 1.0 / (1.0 + math.exp(-z))
    return float(y * 100.0)


def invert_curve_for_branch_share(target_deposit_share_pct: float, curve_fit: dict[str, Any]) -> float:
    """Solve branch share required for a target deposit share using fitted S-curve."""
    if not curve_fit.get("ok"):
        return np.nan
    slope = float(curve_fit.get("slope", 0.0))
    if abs(slope) < EPS:
        return np.nan

    y = min(max(float(target_deposit_share_pct) / 100.0, EPS), 1 - EPS)
    logit_y = math.log(y / (1 - y))
    x = (logit_y - float(curve_fit["intercept"])) / slope
    return float(np.clip(x * 100.0, 0.0, 100.0))


def curve_confidence_band(curve_fit: dict[str, Any]) -> str:
    """Classify S-curve fit confidence into High / Medium / Low."""
    if not curve_fit or not curve_fit.get("ok"):
        return "Low"
    r2 = pd.to_numeric(pd.Series([curve_fit.get("r2", np.nan)]), errors="coerce").iloc[0]
    slope = pd.to_numeric(pd.Series([curve_fit.get("slope", np.nan)]), errors="coerce").iloc[0]
    n_obs = int(curve_fit.get("n_obs", 0) or 0)
    if not np.isfinite(r2) or not np.isfinite(slope) or slope <= 0 or n_obs < 10:
        return "Low"
    if r2 >= 0.25 and n_obs >= 40:
        return "High"
    if r2 >= 0.10 and n_obs >= 20:
        return "Medium"
    return "Low"


def classify_top5_posture(history_df: pd.DataFrame) -> dict[str, Any]:
    """Classify target bank posture vs top-5 threshold over time."""
    out = {
        "posture_class": "insufficient_history",
        "posture_message": "Insufficient history to assess top-5 posture.",
        "posture_headline": "Limited historical context",
        "posture_evidence": "Not enough target-bank yearly observations in the selected scope.",
        "posture_implication": "Treat current signal as point-in-time only.",
        "years_in_top5": 0,
        "years_observed": 0,
        "top5_buffer_pp_start": np.nan,
        "top5_buffer_pp_current": np.nan,
        "top5_buffer_pp_change": np.nan,
    }
    if history_df.empty:
        return out

    h = history_df.copy().sort_values("year")
    years_observed = int(len(h))
    years_in_top5 = int((pd.to_numeric(h["rank"], errors="coerce") <= 5).sum())
    start_buffer = pd.to_numeric(pd.Series([h.iloc[0].get("top5_buffer_pp", np.nan)]), errors="coerce").iloc[0]
    end_buffer = pd.to_numeric(pd.Series([h.iloc[-1].get("top5_buffer_pp", np.nan)]), errors="coerce").iloc[0]
    buffer_change = end_buffer - start_buffer if pd.notna(start_buffer) and pd.notna(end_buffer) else np.nan
    current_rank = int(pd.to_numeric(pd.Series([h.iloc[-1].get("rank", np.nan)]), errors="coerce").fillna(999).iloc[0])
    current_in_top5 = current_rank <= 5
    ever_outside = bool((pd.to_numeric(h["rank"], errors="coerce") > 5).any())
    almost_always_top5 = years_observed >= 2 and years_in_top5 >= max(1, years_observed - 1)

    if current_in_top5 and almost_always_top5 and pd.notna(end_buffer) and end_buffer <= 0.15 and pd.notna(buffer_change) and buffer_change < 0:
        posture_class = "top5_buffer_compressed"
        headline = "Top-5 retained, but the safety buffer is compressed."
        evidence = f"Top-5 in {years_in_top5}/{years_observed} years; latest buffer to cutoff is {end_buffer:+.2f} pp."
        implication = "Defend current rank and monitor competitive gains closely in near-term planning."
    elif current_in_top5 and ever_outside and pd.notna(end_buffer) and end_buffer >= 0:
        posture_class = "top5_recovered"
        headline = "Recovered into top-5 after a temporary dip."
        evidence = f"Latest rank is #{current_rank}; top-5 in {years_in_top5}/{years_observed} years."
        implication = "Prioritize sustainment actions to keep rank resilience."
    elif current_in_top5 and pd.notna(buffer_change) and buffer_change < -0.10:
        posture_class = "top5_retained_buffer_shrinking"
        headline = "Top-5 retained, but buffer is shrinking."
        evidence = f"Buffer moved {buffer_change:+.2f} pp over the observed period."
        implication = "Defensive optimization should focus on preserving buffer, not only rank."
    elif current_in_top5 and pd.notna(buffer_change) and buffer_change > 0.10:
        posture_class = "top5_retained_buffer_improving"
        headline = "Top-5 retained and buffer is improving."
        evidence = f"Buffer improved {buffer_change:+.2f} pp over the observed period."
        implication = "Current strategy appears effective; selective growth can be opportunistic."
    elif not current_in_top5 and pd.notna(buffer_change) and buffer_change > 0.10:
        posture_class = "outside_top5_closing_gap"
        headline = "Outside top-5, but closing the gap."
        evidence = f"Latest rank is #{current_rank}; buffer improved {buffer_change:+.2f} pp."
        implication = "Momentum exists; targeted branch/deposit productivity actions may achieve entry."
    else:
        posture_class = "outside_top5_losing_ground"
        headline = "Outside top-5 and losing relative ground."
        evidence = f"Latest rank is #{current_rank}; buffer change is {buffer_change:+.2f} pp." if pd.notna(buffer_change) else f"Latest rank is #{current_rank}."
        implication = "Requires stronger corrective strategy before expansion assumptions."

    out.update(
        {
            "posture_class": posture_class,
            "posture_message": headline,
            "posture_headline": headline,
            "posture_evidence": evidence,
            "posture_implication": implication,
            "years_in_top5": years_in_top5,
            "years_observed": years_observed,
            "top5_buffer_pp_start": start_buffer,
            "top5_buffer_pp_current": end_buffer,
            "top5_buffer_pp_change": buffer_change,
        }
    )
    return out


def _top_list(df: pd.DataFrame, col: str, n: int = 5) -> list[str]:
    if df.empty:
        return []
    return (
        df.sort_values(col, ascending=False)
        .head(n)["institution_name"]
        .astype(str)
        .tolist()
    )


def _project_deposit_shares(msa_hist: pd.DataFrame, horizon_years: int = 5) -> pd.DataFrame:
    current_year = int(msa_hist["year"].max())
    current = msa_hist[msa_hist["year"] == current_year].copy()

    rows: list[dict[str, Any]] = []
    for bank in sorted(msa_hist["institution_name"].astype(str).unique().tolist()):
        series = msa_hist[msa_hist["institution_name"] == bank].sort_values("year")
        if series.empty:
            continue
        x = series["year"].to_numpy(dtype=float)
        y_share = series["deposit_share_pct"].to_numpy(dtype=float)
        y_br = series["branch_count"].to_numpy(dtype=float)
        slope_share = _safe_slope(x, y_share)
        slope_branch = _safe_slope(x, y_br)

        cur_row = current[current["institution_name"] == bank]
        cur_share = float(cur_row["deposit_share_pct"].iloc[0]) if not cur_row.empty else 0.0
        cur_branch = float(cur_row["branch_count"].iloc[0]) if not cur_row.empty else 0.0

        rows.append(
            {
                "institution_name": bank,
                "current_share": cur_share,
                "current_branch_count": cur_branch,
                "slope_share": slope_share,
                "slope_branch": slope_branch,
                "projected_share_raw": max(0.0, cur_share + slope_share * horizon_years),
            }
        )

    proj = pd.DataFrame(rows)
    if proj.empty:
        return proj

    total = float(proj["projected_share_raw"].sum())
    if total > 0:
        proj["projected_share_pct"] = proj["projected_share_raw"] / total * 100.0
    else:
        proj["projected_share_pct"] = 0.0

    proj = proj.sort_values("projected_share_pct", ascending=False).reset_index(drop=True)
    return proj


def compute_gap_analysis(
    panel_df: pd.DataFrame,
    target_bank: str,
    target_mode: str = "beat_5th",
    manual_target_share: float | None = None,
    margin_pct: float = 0.25,
    horizon_years: int = 5,
) -> pd.DataFrame:
    """Compute required branch share/count to hit top-5-style deposit share targets."""
    if panel_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []

    for msa_name, msa_hist in panel_df.groupby("msa_name"):
        msa_hist = msa_hist.sort_values("year").copy()
        msa_hist["_inst_norm"] = msa_hist["institution_name"].map(_norm_inst)

        name_map = (
            msa_hist.groupby(["_inst_norm", "institution_name"], dropna=False)["deposits"]
            .sum()
            .reset_index()
            .sort_values(["_inst_norm", "deposits"], ascending=[True, False])
            .drop_duplicates("_inst_norm")
            .set_index("_inst_norm")["institution_name"]
            .to_dict()
        )

        msa_hist = (
            msa_hist.groupby(["msa_name", "year", "_inst_norm"], dropna=False)
            .agg(
                branch_count=("branch_count", "sum"),
                deposits=("deposits", "sum"),
                total_branches=("total_branches", "max"),
                total_deposits=("total_deposits", "max"),
            )
            .reset_index()
        )
        msa_hist["institution_name"] = msa_hist["_inst_norm"].map(name_map).fillna(msa_hist["_inst_norm"])
        msa_hist["branch_share_pct"] = np.where(
            msa_hist["total_branches"] > 0,
            msa_hist["branch_count"] / msa_hist["total_branches"] * 100.0,
            0.0,
        )
        msa_hist["deposit_share_pct"] = np.where(
            msa_hist["total_deposits"] > 0,
            msa_hist["deposits"] / msa_hist["total_deposits"] * 100.0,
            0.0,
        )

        current_year = int(msa_hist["year"].max())
        current = msa_hist[msa_hist["year"] == current_year].copy()
        if current.empty:
            continue

        current = current.sort_values("deposit_share_pct", ascending=False).reset_index(drop=True)
        current["rank"] = np.arange(1, len(current) + 1)

        target_norm = _norm_inst(target_bank)
        target_row = current[current["_inst_norm"] == target_norm]
        if target_row.empty:
            current_branch_share = 0.0
            current_deposit_share = 0.0
            current_rank = int(len(current) + 1)
            current_branch_count = 0
        else:
            t = target_row.iloc[0]
            current_branch_share = float(t["branch_share_pct"])
            current_deposit_share = float(t["deposit_share_pct"])
            current_rank = int(t["rank"])
            current_branch_count = int(round(float(t["branch_count"])))

        top5_current = _top_list(current, "deposit_share_pct", n=5)

        projected = _project_deposit_shares(msa_hist, horizon_years=horizon_years)
        top5_projected = projected.head(5)["institution_name"].tolist() if not projected.empty else []

        if len(current) >= 5:
            fifth_share = float(current.iloc[4]["deposit_share_pct"])
        else:
            fifth_share = float(current["deposit_share_pct"].max()) if not current.empty else 0.0

        if len(current) >= 6:
            sixth_share = float(current.iloc[5]["deposit_share_pct"])
        elif len(current) >= 5:
            sixth_share = float(current.iloc[4]["deposit_share_pct"])
        else:
            sixth_share = float(current["deposit_share_pct"].max()) if not current.empty else 0.0

        if target_mode == "manual" and manual_target_share is not None:
            target_share = float(manual_target_share)
            target_basis_rank = "manual"
        elif target_mode == "beat_6th":
            target_share = float(sixth_share + margin_pct)
            target_basis_rank = "6"
        else:
            target_share = float(fifth_share + margin_pct)
            target_basis_rank = "5"

        target_share = float(np.clip(target_share, 0.1, 95.0))
        share_gap_pp = float(target_share - current_deposit_share)
        within_target_tolerance = bool(abs(share_gap_pp) <= 0.05)

        target_series = msa_hist[msa_hist["_inst_norm"] == target_norm].sort_values("year")
        if len(target_series) >= 2:
            slope_target_dep = _safe_slope(
                target_series["year"].to_numpy(dtype=float),
                target_series["deposit_share_pct"].to_numpy(dtype=float),
            )
        else:
            slope_target_dep = 0.0

        if current_deposit_share >= target_share or within_target_tolerance:
            years_to_target = 0.0
        elif slope_target_dep > 0:
            years_to_target = float((target_share - current_deposit_share) / slope_target_dep)
        else:
            years_to_target = np.nan

        # Build yearly top-5 buffer history for posture classification.
        hist_rows: list[dict[str, Any]] = []
        for yr, yg in msa_hist.groupby("year"):
            ys = yg.sort_values("deposit_share_pct", ascending=False).reset_index(drop=True)
            if ys.empty:
                continue
            ys["rank"] = np.arange(1, len(ys) + 1)
            top5_cut = float(ys.iloc[4]["deposit_share_pct"]) if len(ys) >= 5 else float(ys["deposit_share_pct"].max())
            y_target = ys[ys["_inst_norm"] == target_norm]
            if y_target.empty:
                continue
            yt = y_target.iloc[0]
            dep_share = float(yt["deposit_share_pct"])
            hist_rows.append(
                {
                    "year": int(yr),
                    "rank": int(yt["rank"]),
                    "deposit_share_pct": dep_share,
                    "branch_share_pct": float(yt["branch_share_pct"]),
                    "branch_count": int(round(float(yt["branch_count"]))),
                    "top5_cutoff_pct": top5_cut,
                    "top5_buffer_pp": dep_share - top5_cut,
                }
            )
        target_hist = pd.DataFrame(hist_rows).sort_values("year") if hist_rows else pd.DataFrame()
        posture = classify_top5_posture(target_hist)

        top5_buffer_pp_current = float(current_deposit_share - fifth_share)
        top5_buffer_pp_change = posture.get("top5_buffer_pp_change", np.nan)
        if pd.isna(top5_buffer_pp_change) and pd.notna(posture.get("top5_buffer_pp_start", np.nan)):
            top5_buffer_pp_change = float(top5_buffer_pp_current - posture["top5_buffer_pp_start"])

        # If there is no current footprint, force posture to explicit no-footprint framing.
        if target_row.empty:
            posture["posture_class"] = "no_current_footprint"
            posture["posture_message"] = "No current footprint in selected MSA."
            posture["posture_headline"] = "No current footprint in selected MSA."
            posture["posture_evidence"] = "Target bank has no branches/deposit share in the latest year for this market."
            posture["posture_implication"] = "Entry strategy should be treated as greenfield in this MSA."
            top5_buffer_pp_change = np.nan

        curve_fit = fit_s_curve_logit(msa_hist[["branch_share_pct", "deposit_share_pct"]])
        curve_r2 = float(curve_fit.get("r2", np.nan)) if curve_fit.get("ok") else np.nan
        curve_slope = float(curve_fit.get("slope", np.nan)) if curve_fit.get("ok") else np.nan
        curve_n_obs = int(curve_fit.get("n_obs", 0)) if curve_fit.get("ok") else 0
        confidence_band = curve_confidence_band(curve_fit)

        # Reliability guard:
        # Use S-curve inversion only when shape is usable (positive slope + minimum fit quality).
        curve_usable = bool(
            curve_fit.get("ok")
            and np.isfinite(curve_r2)
            and np.isfinite(curve_slope)
            and curve_slope > 0
            and curve_r2 >= 0.05
            and curve_n_obs >= 20
        )

        if within_target_tolerance:
            required_branch_method = "at_target_tolerance"
            required_branch_share = float(current_branch_share)
        else:
            required_branch_method = "s_curve"
            if curve_usable:
                required_branch_share = invert_curve_for_branch_share(target_share, curve_fit)
            else:
                required_branch_share = np.nan

            if not np.isfinite(required_branch_share):
                required_branch_method = "proportional_fallback"
                if current_deposit_share > 0 and current_branch_share > 0:
                    required_branch_share = current_branch_share * (target_share / current_deposit_share)
                else:
                    # No reliable current footprint to scale from: use parity approximation.
                    required_branch_share = target_share
        required_branch_share = float(np.clip(required_branch_share, 0.0, 100.0))

        market_branches = int(round(float(current["total_branches"].max()))) if "total_branches" in current.columns else 0
        required_branch_count = int(math.ceil(required_branch_share / 100.0 * market_branches)) if market_branches > 0 else 0
        branch_deficit = int(required_branch_count - current_branch_count)

        current_top5_df = current[current["institution_name"].isin(top5_current)]
        top5_avg_branch_count = float(current_top5_df["branch_count"].mean()) if not current_top5_df.empty else np.nan

        growth_vals = []
        for bank in top5_current:
            series = msa_hist[msa_hist["institution_name"] == bank].sort_values("year")
            if len(series) < 2:
                growth_vals.append(0.0)
                continue
            first = float(series.iloc[0]["branch_count"])
            last = float(series.iloc[-1]["branch_count"])
            years_span = float(series.iloc[-1]["year"] - series.iloc[0]["year"])
            growth_vals.append(_safe_cagr(first, last, years_span) * 100.0)

        top5_avg_growth_pct = float(np.nanmean(growth_vals)) if growth_vals else np.nan

        rows.append(
            {
                "msa_name": msa_name,
                "current_year": current_year,
                "current_rank": current_rank,
                "current_branch_count": current_branch_count,
                "current_branch_share_pct": current_branch_share,
                "current_deposit_share_pct": current_deposit_share,
                "target_deposit_share_pct": target_share,
                "target_basis_rank": target_basis_rank,
                "target_deposit_share_slope_pp_per_year": slope_target_dep,
                "years_to_target_at_trend": years_to_target,
                "top5_buffer_pp_current": top5_buffer_pp_current,
                "top5_buffer_pp_change": top5_buffer_pp_change,
                "years_in_top5": int(posture.get("years_in_top5", 0)),
                "years_observed": int(posture.get("years_observed", 0)),
                "posture_class": posture.get("posture_class", ""),
                "posture_message": posture.get("posture_message", ""),
                "posture_headline": posture.get("posture_headline", ""),
                "posture_evidence": posture.get("posture_evidence", ""),
                "posture_implication": posture.get("posture_implication", ""),
                "required_branch_share_pct": required_branch_share,
                "required_branch_count": required_branch_count,
                "branch_deficit": branch_deficit,
                "top5_current": ", ".join(top5_current),
                "top5_projected_5y": ", ".join(top5_projected),
                "top5_avg_branch_count": top5_avg_branch_count,
                "top5_avg_branch_growth_pct": top5_avg_growth_pct,
                "curve_r2": curve_r2,
                "curve_n_obs": curve_n_obs,
                "curve_usable": bool(curve_usable),
                "curve_confidence_band": confidence_band,
                "required_branch_method": required_branch_method,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["branch_deficit", "target_deposit_share_pct"], ascending=[False, False]).reset_index(drop=True)


def compute_competitive_landscape(panel_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Per-MSA concentration, churn, and stability proxies."""
    if panel_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for msa_name, g in panel_df.groupby("msa_name"):
        g = g.sort_values(["year", "deposit_share_pct"], ascending=[True, False])
        latest_year = int(g["year"].max())
        latest = g[g["year"] == latest_year].copy()

        hhi = float(latest["deposit_share_pct"].pow(2).sum())
        competitors = int(latest["institution_name"].nunique())

        yoy = g.sort_values(["institution_name", "year"]).copy()
        yoy["delta"] = yoy.groupby("institution_name")["deposit_share_pct"].diff().abs()
        mean_abs_delta = float(yoy["delta"].mean()) if yoy["delta"].notna().any() else 0.0

        years = sorted(g["year"].unique().tolist())
        churn_vals = []
        for y0, y1 in zip(years[:-1], years[1:], strict=False):
            top0 = set(g[g["year"] == y0].head(top_n)["institution_name"].astype(str).tolist())
            top1 = set(g[g["year"] == y1].head(top_n)["institution_name"].astype(str).tolist())
            union = top0 | top1
            inter = top0 & top1
            churn = 1.0 - (len(inter) / len(union)) if union else 0.0
            churn_vals.append(churn)

        churn_rate = float(np.mean(churn_vals)) if churn_vals else 0.0

        hhi_norm = float(np.clip((hhi - 1000.0) / 3000.0, 0.0, 1.0))
        stability_norm = float(np.clip(1.0 - (mean_abs_delta / 10.0), 0.0, 1.0))
        churn_norm = float(np.clip(1.0 - churn_rate, 0.0, 1.0))
        switch_difficulty = 100.0 * (0.45 * hhi_norm + 0.35 * stability_norm + 0.20 * churn_norm)

        msa_population = float(latest["msa_population"].dropna().iloc[0]) if "msa_population" in latest.columns and latest["msa_population"].notna().any() else np.nan
        total_branches = float(latest["total_branches"].max()) if "total_branches" in latest.columns else np.nan
        branches_per_10k = (total_branches / msa_population * 10000.0) if pd.notna(msa_population) and msa_population > 0 else np.nan

        rows.append(
            {
                "msa_name": msa_name,
                "latest_year": latest_year,
                "hhi": hhi,
                "num_competitors": competitors,
                "mean_abs_share_change_pct": mean_abs_delta,
                "top5_churn_rate": churn_rate,
                "switching_difficulty_index": switch_difficulty,
                "msa_population": msa_population,
                "branches_per_10k": branches_per_10k,
            }
        )

    return pd.DataFrame(rows).sort_values("switching_difficulty_index", ascending=False).reset_index(drop=True)


def compute_geographic_coverage(
    county_market_df: pd.DataFrame,
    msa_name: str,
    year: int,
    coverage_target_pct: float = 80.0,
    tract_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Estimate how many counties/tracts are needed to cover X% of population."""
    result: dict[str, Any] = {
        "summary": {},
        "county_table": pd.DataFrame(),
        "tract_table": pd.DataFrame(),
    }

    if county_market_df.empty:
        return result

    cdf = county_market_df[(county_market_df["msa_name"] == msa_name) & (county_market_df["year"] == int(year))].copy()
    if cdf.empty:
        return result

    cdf["population"] = pd.to_numeric(cdf.get("population", np.nan), errors="coerce")
    cdf = cdf[cdf["population"].notna() & (cdf["population"] > 0)].copy()
    if cdf.empty:
        return result

    cdf = cdf.sort_values("population", ascending=False).reset_index(drop=True)
    total_pop = float(cdf["population"].sum())
    cdf["population_share_pct"] = cdf["population"] / total_pop * 100.0
    cdf["cum_population_share_pct"] = cdf["population_share_pct"].cumsum()

    target = float(np.clip(coverage_target_pct, 1.0, 100.0))
    need_mask = cdf["cum_population_share_pct"] <= target
    cutoff = int(need_mask.sum())
    if cutoff < len(cdf):
        cutoff += 1
    cutoff = min(max(cutoff, 1), len(cdf))

    core = cdf.head(cutoff).copy()
    total_counties = int(cdf["county_clean"].nunique())
    counties_needed = int(core["county_clean"].nunique())
    compactness = counties_needed / total_counties if total_counties > 0 else np.nan

    compact_label = "Compact" if compactness <= 0.35 else ("Balanced" if compactness <= 0.65 else "Dispersed")

    result["summary"] = {
        "total_population": total_pop,
        "coverage_target_pct": target,
        "counties_total": total_counties,
        "counties_needed": counties_needed,
        "branches_in_needed_counties": int(core["county_branches"].sum()),
        "compactness_ratio": compactness,
        "dispersion_label": compact_label,
    }
    result["county_table"] = cdf[[
        "county", "county_branches", "county_deposits", "population", "population_share_pct", "cum_population_share_pct",
    ]].copy()

    if tract_df is not None and not tract_df.empty and "county_fips" in cdf.columns and cdf["county_fips"].notna().any():
        tract = tract_df.copy()
        tract["county_fips"] = tract.get("county_fips", pd.Series(index=tract.index, dtype=object)).astype(str)
        tract["population"] = pd.to_numeric(tract.get("population", np.nan), errors="coerce")
        tract = tract[tract["population"].notna() & (tract["population"] > 0)]

        county_fips = set(cdf["county_fips"].dropna().astype(str).tolist())
        tract = tract[tract["county_fips"].isin(county_fips)].copy()

        if not tract.empty:
            tract = tract.sort_values("population", ascending=False).reset_index(drop=True)
            t_total = float(tract["population"].sum())
            tract["population_share_pct"] = tract["population"] / t_total * 100.0
            tract["cum_population_share_pct"] = tract["population_share_pct"].cumsum()
            result["tract_table"] = tract[[
                "tract_name", "county_name", "population", "population_share_pct", "cum_population_share_pct",
            ]].copy()

            mask = tract["cum_population_share_pct"] <= target
            t_cutoff = int(mask.sum())
            if t_cutoff < len(tract):
                t_cutoff += 1
            t_cutoff = min(max(t_cutoff, 1), len(tract))
            result["summary"]["tracts_needed"] = int(t_cutoff)
            result["summary"]["tracts_total"] = int(len(tract))

    return result


def fit_share_regression(
    panel_df: pd.DataFrame,
    msa_name: str,
) -> dict[str, Any]:
    """Fit MSA-level panel regression: deposit_share ~ branch_share + controls."""
    if panel_df.empty:
        return {"ok": False, "reason": "No panel data"}

    df = panel_df[panel_df["msa_name"] == msa_name].copy()
    if df.empty:
        return {"ok": False, "reason": "No rows for selected MSA"}

    df["year_idx"] = pd.to_numeric(df["year"], errors="coerce") - pd.to_numeric(df["year"], errors="coerce").min()
    df["log_msa_population"] = np.log1p(pd.to_numeric(df.get("msa_population", np.nan), errors="coerce"))
    df["msa_median_income_k"] = pd.to_numeric(df.get("msa_median_income", np.nan), errors="coerce") / 1000.0

    y_col = "deposit_share_pct"
    x_cols = [
        "branch_share_pct",
        "year_idx",
        "hhi",
        "num_competitors",
        "log_msa_population",
        "msa_median_income_k",
        "msa_pop_growth_1y",
        "msa_income_growth_1y",
    ]

    available = [c for c in x_cols if c in df.columns]
    use_cols = [y_col] + available
    train = df[use_cols].replace([np.inf, -np.inf], np.nan).dropna()

    if len(train) < 20 or "branch_share_pct" not in available:
        return {
            "ok": False,
            "reason": "Need at least 20 rows with branch_share and controls",
            "n_obs": int(len(train)),
        }

    X = train[available].to_numpy(dtype=float)
    y = train[y_col].to_numpy(dtype=float)

    X_design = np.column_stack([np.ones(len(train)), X])
    beta, *_ = np.linalg.lstsq(X_design, y, rcond=None)

    pred = X_design @ beta
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    coeffs = {"intercept": float(beta[0])}
    for idx, col in enumerate(available, start=1):
        coeffs[col] = float(beta[idx])

    latest = df.sort_values("year").iloc[-1]
    controls_latest = {col: float(latest[col]) for col in available if col != "branch_share_pct" and pd.notna(latest[col])}

    return {
        "ok": True,
        "n_obs": int(len(train)),
        "r2": r2,
        "features": available,
        "coefficients": coeffs,
        "controls_latest": controls_latest,
    }


def invert_regression_for_branch_share(
    target_deposit_share_pct: float,
    model_result: dict[str, Any],
    controls_override: dict[str, float] | None = None,
) -> float:
    if not model_result.get("ok"):
        return np.nan

    coeffs = model_result.get("coefficients", {})
    beta_branch = float(coeffs.get("branch_share_pct", np.nan))
    if not np.isfinite(beta_branch) or abs(beta_branch) < EPS:
        return np.nan

    rhs = float(target_deposit_share_pct) - float(coeffs.get("intercept", 0.0))
    controls = model_result.get("controls_latest", {}).copy()
    if controls_override:
        controls.update(controls_override)

    for feat, val in controls.items():
        if feat in coeffs:
            rhs -= float(coeffs[feat]) * float(val)

    required = rhs / beta_branch
    return float(np.clip(required, 0.0, 100.0))


def format_top5_comparison(current_top5: str, projected_top5: str) -> str:
    c = [x.strip() for x in str(current_top5).split(",") if x.strip()]
    p = [x.strip() for x in str(projected_top5).split(",") if x.strip()]
    if not c and not p:
        return ""
    return f"Now: {', '.join(c[:5])} | +5Y: {', '.join(p[:5])}"
