from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import data, plots, ui


@st.cache_data(ttl=600, show_spinner="Contacting the USGS feed ...")
def _recent(period: str) -> pd.DataFrame:
    from src.ingest import fetch_recent
    return fetch_recent(period=period, level="4.5")


def render() -> None:
    ui.page_header("Live feed",
                   "Recent earthquakes of M >= 4.5 in the study region from the public USGS feed "
                   "(refreshed at most every 10 minutes). Optional panel; the rest of the "
                   "dashboard does not depend on it.", kicker="LIVE")
    top = st.columns([3, 1])
    period = top[0].radio("Period", ["day", "week", "month"], index=1, horizontal=True)
    if top[1].button("Refresh now"):
        _recent.clear()
    try:
        df = _recent(period)
    except Exception as exc:                      # network, HTTP or parsing problems
        st.warning(f"The live feed could not be reached ({type(exc).__name__}). "
                   "Try again later.")
        return
    if df.empty:
        st.info("No events of M >= 4.5 in this period.")
        return

    c = st.columns(3)
    c[0].metric("Events", len(df))
    c[1].metric("Largest magnitude", f"{df['mag'].max():.1f}")
    c[2].metric("Latest event (UTC)", df["time"].max().strftime("%Y-%m-%d %H:%M"))
    st.plotly_chart(plots.events_map(df.dropna(subset=["mag", "depth"])), key="live_map")
    st.subheader("Recent events")
    show = df.assign(time=df["time"].dt.strftime("%Y-%m-%d %H:%M"))[
        ["time", "mag", "depth", "latitude", "longitude", "place"]]
    ui.show_table(show.round({"depth": 0, "latitude": 2, "longitude": 2}))

    res = data.load_json("forecast_results.json")
    if res:
        month = pd.Period(res["forecast_month"], freq="M")
        now = pd.Timestamp.now(tz="UTC")
        if now.to_period("M").strftime("%Y-%m") == str(month) and period == "month":
            observed = int((df["time"] >= month.start_time.tz_localize("UTC")).sum())
            st.subheader(f"Forecast month {month}: so far")
            c = st.columns(2)
            c[0].metric("Observed events M >= 4.5 (all, incl. aftershocks)", observed)
            c[1].metric("Forecast independent mainshocks (whole month)",
                        f"{res['forecast_total_mu']['expanding']:.0f}")
            ui.note("Not a like-for-like comparison: the feed counts every event, the forecast "
                    "counts declustered mainshocks in active cells only, so observed counts are "
                    "expected to be higher.")
