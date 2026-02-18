"""Executive strategy brief analysis engine.

Builds market-level priority scores, action recommendations, risk hotspots,
and markdown brief outputs for a selected bank.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EARTH_RADIUS_MILES = 3959.0


def _minmax(series: pd.Series, default: float = 0.5) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    if s.empty:
        return s
    mn, mx = float(s.min()), float(s.max())
    if mx <= mn:
        return pd.Series(default, index=s.index)
    return (s - mn) / (mx - mn)


def _safe_market_col(df: pd.DataFrame, market_col: str) -> pd.DataFrame:
    out = df.copy()
    if market_col not in out.columns:
        out[market_col] = "Unknown"
    out[market_col] = out[market_col].astype(str).str.strip()
    out = out[out[market_col].ne("")].copy()
    return out


def _compute_target_branch_pressure(
    branches_df: pd.DataFrame,
    target_bank: str,
    radius_miles: float,
    market_col: str,
) -> pd.DataFrame:
    """Compute branch-level competitor pressure + spacing for target branches."""
    required = {"institution_name", "latitude", "longitude", market_col}
    if not required.issubset(branches_df.columns):
        return pd.DataFrame()

    valid = branches_df.dropna(subset=["latitude", "longitude"]).copy()
    if valid.empty:
        return pd.DataFrame()

    target = valid[
        valid["institution_name"].str.contains(target_bank, case=False, na=False)
    ].copy()
    if target.empty:
        return pd.DataFrame()

    target_coords = np.radians(target[["latitude", "longitude"]].values)

    # Same-bank nearest neighbor
    if len(target) >= 2:
        target_tree = cKDTree(target_coords)
        own_dist_rad, _ = target_tree.query(target_coords, k=2)
        target["nearest_own_miles"] = own_dist_rad[:, 1] * EARTH_RADIUS_MILES
    else:
        target["nearest_own_miles"] = np.nan

    # Competitor proximity + density
    competitors = valid[
        ~valid["institution_name"].str.contains(target_bank, case=False, na=False)
    ].copy()
    if competitors.empty:
        target["nearest_competitor_miles"] = np.nan
        target["competitors_within_radius"] = 0
        return target

    comp_coords = np.radians(competitors[["latitude", "longitude"]].values)
    comp_tree = cKDTree(comp_coords)
    comp_dist_rad, _ = comp_tree.query(target_coords, k=1)
    target["nearest_competitor_miles"] = comp_dist_rad * EARTH_RADIUS_MILES

    radius_rad = radius_miles / EARTH_RADIUS_MILES
    counts = [len(comp_tree.query_ball_point(coord, radius_rad)) for coord in target_coords]
    target["competitors_within_radius"] = counts

    return target


def _classify_action(row: pd.Series) -> str:
    if row.get("target_branches", 0) == 0 and row.get("market_scale_norm", 0) >= 0.55:
        return "Enter Market"
    if row.get("efficiency_gap_norm", 0) >= 0.6 and row.get("overlap_norm", 0) >= 0.55 and row.get("target_branches", 0) >= 3:
        return "Optimize Overlap"
    if row.get("growth_headroom_norm", 0) >= 0.55 and row.get("target_branches", 0) > 0:
        return "Expand Share"
    if row.get("pressure_norm", 0) >= 0.7 and row.get("deposit_share_pct", 0) >= row.get("branch_share_pct", 0):
        return "Defend Core"
    if row.get("pressure_norm", 0) >= 0.7 and row.get("target_branches", 0) == 0 and row.get("market_scale_norm", 0) >= 0.45:
        return "Preemptive Entry"
    return "Monitor"


def _action_reason(row: pd.Series) -> str:
    action = row.get("recommended_action", "Monitor")
    if action == "Enter Market":
        return "No current footprint in a large market."
    if action == "Optimize Overlap":
        return "Branch share exceeds deposit share with dense same-bank spacing."
    if action == "Expand Share":
        return "Under-penetrated versus expected footprint baseline."
    if action == "Defend Core":
        return "High local competitor pressure around productive footprint."
    if action == "Preemptive Entry":
        return "Competitor density and market scale indicate defensive entry option."
    return "No dominant urgency signal."


def build_market_strategy_dataset(
    branches_df: pd.DataFrame,
    sod_df: pd.DataFrame,
    target_bank: str,
    market_col: str = "county",
    radius_miles: float = 5.0,
) -> dict[str, Any]:
    """Compute market-level strategy table + branch pressure diagnostics."""
    required_branch_cols = {"institution_name", market_col}
    if not required_branch_cols.issubset(branches_df.columns):
        return {
            "status": "error",
            "message": f"Branches missing required columns: {sorted(required_branch_cols - set(branches_df.columns))}",
            "market_strategy": pd.DataFrame(),
            "target_branch_pressure": pd.DataFrame(),
        }

    branches = _safe_market_col(branches_df, market_col)
    if branches.empty:
        return {
            "status": "error",
            "message": "No branch rows available after preprocessing.",
            "market_strategy": pd.DataFrame(),
            "target_branch_pressure": pd.DataFrame(),
        }

    target_mask = branches["institution_name"].str.contains(target_bank, case=False, na=False)
    target_branches = branches[target_mask].copy()

    market_stats = branches.groupby(market_col).agg(
        market_branches=("institution_name", "count"),
        market_banks=("institution_name", "nunique"),
    ).reset_index()

    target_market_branches = target_branches.groupby(market_col).size().reset_index(name="target_branches")
    market_df = market_stats.merge(target_market_branches, on=market_col, how="left")
    market_df["target_branches"] = market_df["target_branches"].fillna(0).astype(int)

    # Deposit-side metrics
    sod = sod_df.copy()
    has_sod = {"institution_name", market_col, "deposits"}.issubset(sod.columns) and not sod.empty
    if has_sod:
        sod = _safe_market_col(sod, market_col)
        sod["deposits"] = pd.to_numeric(sod["deposits"], errors="coerce").fillna(0)
        market_dep = sod.groupby(market_col).agg(
            market_deposits=("deposits", "sum"),
        ).reset_index()
        target_dep = sod[sod["institution_name"].str.contains(target_bank, case=False, na=False)].groupby(market_col).agg(
            target_deposits=("deposits", "sum"),
        ).reset_index()
        market_df = market_df.merge(market_dep, on=market_col, how="left")
        market_df = market_df.merge(target_dep, on=market_col, how="left")
    else:
        market_df["market_deposits"] = 0.0
        market_df["target_deposits"] = 0.0

    market_df["market_deposits"] = pd.to_numeric(market_df["market_deposits"], errors="coerce").fillna(0.0)
    market_df["target_deposits"] = pd.to_numeric(market_df["target_deposits"], errors="coerce").fillna(0.0)

    total_branches = len(branches)
    total_target_branches = len(target_branches)
    total_market_deposits = float(market_df["market_deposits"].sum())
    total_target_deposits = float(market_df["target_deposits"].sum())

    global_branch_share_pct = (total_target_branches / total_branches * 100) if total_branches > 0 else 0.0
    global_deposit_share_pct = (total_target_deposits / total_market_deposits * 100) if total_market_deposits > 0 else 0.0

    market_df["branch_share_pct"] = np.where(
        market_df["market_branches"] > 0,
        market_df["target_branches"] / market_df["market_branches"] * 100,
        0.0,
    )
    market_df["deposit_share_pct"] = np.where(
        market_df["market_deposits"] > 0,
        market_df["target_deposits"] / market_df["market_deposits"] * 100,
        0.0,
    )
    market_df["share_gap_pct"] = market_df["deposit_share_pct"] - market_df["branch_share_pct"]
    market_df["expected_target_branches"] = market_df["market_branches"] * (global_branch_share_pct / 100.0)
    market_df["branch_gap"] = market_df["expected_target_branches"] - market_df["target_branches"]
    market_df["growth_headroom"] = (global_branch_share_pct - market_df["branch_share_pct"]).clip(lower=0)
    market_df["efficiency_gap"] = (market_df["branch_share_pct"] - market_df["deposit_share_pct"]).clip(lower=0)

    # Branch-level pressure diagnostics
    branch_pressure = _compute_target_branch_pressure(branches, target_bank, radius_miles, market_col)
    if not branch_pressure.empty:
        pressure_market = branch_pressure.groupby(market_col).agg(
            avg_competitors_within_radius=("competitors_within_radius", "mean"),
            p75_competitors_within_radius=("competitors_within_radius", lambda x: x.quantile(0.75)),
            avg_nearest_own_miles=("nearest_own_miles", "mean"),
            avg_nearest_competitor_miles=("nearest_competitor_miles", "mean"),
        ).reset_index()
        market_df = market_df.merge(pressure_market, on=market_col, how="left")
    else:
        market_df["avg_competitors_within_radius"] = 0.0
        market_df["p75_competitors_within_radius"] = 0.0
        market_df["avg_nearest_own_miles"] = np.nan
        market_df["avg_nearest_competitor_miles"] = np.nan

    market_df["avg_competitors_within_radius"] = market_df["avg_competitors_within_radius"].fillna(0.0)
    market_df["p75_competitors_within_radius"] = market_df["p75_competitors_within_radius"].fillna(0.0)

    # Scoring components (normalized)
    scale_base = np.log1p(market_df["market_deposits"]) if market_df["market_deposits"].sum() > 0 else market_df["market_branches"]
    market_df["market_scale_norm"] = _minmax(scale_base)
    market_df["growth_headroom_norm"] = _minmax(market_df["growth_headroom"])
    market_df["pressure_norm"] = _minmax(market_df["avg_competitors_within_radius"])
    market_df["efficiency_gap_norm"] = _minmax(market_df["efficiency_gap"])
    market_df["overlap_norm"] = _minmax(1.0 / (1.0 + market_df["avg_nearest_own_miles"].fillna(999.0)))
    market_df["entry_bonus_norm"] = np.where(market_df["target_branches"] == 0, 1.0, 0.0)

    market_df["priority_score"] = (
        100
        * (
            0.30 * market_df["market_scale_norm"]
            + 0.25 * market_df["growth_headroom_norm"]
            + 0.20 * market_df["pressure_norm"]
            + 0.15 * market_df["efficiency_gap_norm"]
            + 0.10 * market_df["overlap_norm"]
            + 0.10 * market_df["entry_bonus_norm"]
        )
    ).clip(0, 100).round(1)

    market_df["recommended_action"] = market_df.apply(_classify_action, axis=1)
    market_df["action_reason"] = market_df.apply(_action_reason, axis=1)

    market_df = market_df.sort_values("priority_score", ascending=False).reset_index(drop=True)

    summary = {
        "total_markets": int(len(market_df)),
        "target_presence_markets": int((market_df["target_branches"] > 0).sum()),
        "zero_presence_markets": int((market_df["target_branches"] == 0).sum()),
        "high_priority_markets": int((market_df["priority_score"] >= 70).sum()),
        "global_branch_share_pct": float(global_branch_share_pct),
        "global_deposit_share_pct": float(global_deposit_share_pct),
        "total_target_branches": int(total_target_branches),
        "total_target_deposits": float(total_target_deposits),
        "radius_miles": float(radius_miles),
        "market_col": market_col,
        "target_bank": target_bank,
    }

    return {
        "status": "success",
        "message": "",
        "market_strategy": market_df,
        "target_branch_pressure": branch_pressure,
        "summary": summary,
    }


def derive_main_insights(
    strategy_result: dict[str, Any],
    top_n_markets: int = 5,
    top_n_hotspots: int = 5,
) -> dict[str, list[str]]:
    """Create concise insight bullets from strategy outputs."""
    market_df = strategy_result.get("market_strategy", pd.DataFrame())
    branch_pressure = strategy_result.get("target_branch_pressure", pd.DataFrame())
    summary = strategy_result.get("summary", {})

    insights = {"headline": [], "priority_markets": [], "risk_hotspots": []}
    if market_df.empty:
        insights["headline"].append("No market data available for insight generation.")
        return insights

    target_bank = summary.get("target_bank", "Selected bank")
    branch_share = summary.get("global_branch_share_pct", 0.0)
    deposit_share = summary.get("global_deposit_share_pct", 0.0)

    insights["headline"].append(
        f"{target_bank} operates in {summary.get('target_presence_markets', 0)} of {summary.get('total_markets', 0)} markets in this scope."
    )
    insights["headline"].append(
        f"Share profile: {branch_share:.2f}% branch share vs {deposit_share:.2f}% deposit share."
    )
    if deposit_share > branch_share * 1.1:
        insights["headline"].append("Deposit share materially exceeds branch share, indicating above-weight productivity.")
    elif deposit_share < branch_share * 0.9:
        insights["headline"].append("Deposit share trails branch share, indicating under-indexed productivity.")

    top_markets = market_df.head(top_n_markets)
    for _, row in top_markets.iterrows():
        market_name = row.get(summary.get("market_col", "market"), "Unknown")
        insights["priority_markets"].append(
            f"{market_name}: {row.get('recommended_action', 'Monitor')} (score {row.get('priority_score', 0):.1f}) — {row.get('action_reason', '')}"
        )

    if not branch_pressure.empty and "competitors_within_radius" in branch_pressure.columns:
        hotspots = branch_pressure.sort_values("competitors_within_radius", ascending=False).head(top_n_hotspots)
        for _, row in hotspots.iterrows():
            branch_name = row.get("branch_name", "Branch")
            city = row.get("city", "")
            comp = int(row.get("competitors_within_radius", 0))
            dist = row.get("nearest_competitor_miles", np.nan)
            dist_txt = f"{dist:.2f} mi" if pd.notna(dist) else "N/A"
            insights["risk_hotspots"].append(
                f"{branch_name} ({city}): {comp} competitors within radius, nearest competitor {dist_txt}."
            )

    return insights


def build_strategy_brief_markdown(
    strategy_result: dict[str, Any],
    insights: dict[str, list[str]],
    scope_label: str,
    top_n_markets: int = 10,
    top_n_hotspots: int = 10,
) -> str:
    """Build downloadable markdown executive brief."""
    summary = strategy_result.get("summary", {})
    market_df = strategy_result.get("market_strategy", pd.DataFrame())
    branch_pressure = strategy_result.get("target_branch_pressure", pd.DataFrame())

    target_bank = summary.get("target_bank", "Selected bank")
    ts = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    market_col = summary.get("market_col", "market")

    lines: list[str] = []
    lines.append(f"# Executive Strategy Brief - {target_bank}")
    lines.append("")
    lines.append(f"- Scope: {scope_label}")
    lines.append(f"- Generated: {ts}")
    lines.append(f"- Competitor Radius: {summary.get('radius_miles', 0):.1f} miles")
    lines.append("")
    lines.append("## Key Metrics")
    lines.append("")
    lines.append(f"- Markets Analyzed: {summary.get('total_markets', 0)}")
    lines.append(f"- Markets with Target Presence: {summary.get('target_presence_markets', 0)}")
    lines.append(f"- High Priority Markets (score >= 70): {summary.get('high_priority_markets', 0)}")
    lines.append(f"- Branch Share: {summary.get('global_branch_share_pct', 0):.2f}%")
    lines.append(f"- Deposit Share: {summary.get('global_deposit_share_pct', 0):.2f}%")
    lines.append("")

    lines.append("## Headline Insights")
    lines.append("")
    for line in insights.get("headline", []):
        lines.append(f"- {line}")
    lines.append("")

    lines.append("## Priority Market Actions")
    lines.append("")
    for line in insights.get("priority_markets", []):
        lines.append(f"- {line}")
    lines.append("")

    lines.append("## Branch Risk Hotspots")
    lines.append("")
    for line in insights.get("risk_hotspots", []):
        lines.append(f"- {line}")
    lines.append("")

    if not market_df.empty:
        top_markets = market_df.head(top_n_markets)
        lines.append("## Top Markets Table")
        lines.append("")
        lines.append(f"| {market_col.title()} | Action | Priority Score | Branch Share % | Deposit Share % |")
        lines.append("|---|---|---:|---:|---:|")
        for _, row in top_markets.iterrows():
            market_name = str(row.get(market_col, "Unknown")).replace("|", "/")
            lines.append(
                f"| {market_name} | {row.get('recommended_action', 'Monitor')} | "
                f"{row.get('priority_score', 0):.1f} | {row.get('branch_share_pct', 0):.2f} | {row.get('deposit_share_pct', 0):.2f} |"
            )
        lines.append("")

    if not branch_pressure.empty and {"branch_name", "competitors_within_radius"}.issubset(branch_pressure.columns):
        top_hot = branch_pressure.sort_values("competitors_within_radius", ascending=False).head(top_n_hotspots)
        lines.append("## Branch Hotspot Table")
        lines.append("")
        lines.append("| Branch | City | Competitors Within Radius | Nearest Competitor (mi) | Nearest Own (mi) |")
        lines.append("|---|---|---:|---:|---:|")
        for _, row in top_hot.iterrows():
            name = str(row.get("branch_name", "Branch")).replace("|", "/")
            city = str(row.get("city", "")).replace("|", "/")
            comp = int(row.get("competitors_within_radius", 0))
            ncomp = row.get("nearest_competitor_miles", np.nan)
            nown = row.get("nearest_own_miles", np.nan)
            ncomp_txt = f"{ncomp:.2f}" if pd.notna(ncomp) else "N/A"
            nown_txt = f"{nown:.2f}" if pd.notna(nown) else "N/A"
            lines.append(f"| {name} | {city} | {comp} | {ncomp_txt} | {nown_txt} |")
        lines.append("")

    return "\n".join(lines)
