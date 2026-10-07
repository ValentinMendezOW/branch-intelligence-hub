"""Controls for optional historical validation, separate from data vintage."""

from datetime import date, datetime, timedelta

import streamlit as st


def render_greenfield_cutoff() -> date:
    today = date.today()
    minimum, maximum = date(1994, 1, 1), today - timedelta(days=1)
    default = today - timedelta(days=730)
    saved = st.session_state.get(
        "gf_cutoff",
        st.session_state.get("sb_as_of", st.session_state.get("hub_cfg", {}).get("as_of_date", default)),
    )
    if isinstance(saved, datetime):
        saved = saved.date()
    if not isinstance(saved, date) or not minimum <= saved <= maximum:
        saved = default
        st.info("The previous backtest date was outside the valid historical range. Reset to two years ago.")

    cutoff = st.date_input(
        "Backtest cutoff date", value=saved, min_value=minimum, max_value=maximum,
        key="_gf_cutoff_input",
        help="Only for this openings backtest. It does not change the deposit snapshot or the source release dates.",
    )
    # Keep the value when Streamlit removes this page's widget on navigation.
    st.session_state["gf_cutoff"] = cutoff
    st.caption(
        "Optional historical check, not the age of the data. The starting default is two years ago. "
        "Branches established before this cutoff form the earlier network; openings from the cutoff "
        "onward are the comparison set in the loaded branch data."
    )
    return cutoff
