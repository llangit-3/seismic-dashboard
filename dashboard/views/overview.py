from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import data, plots, ui

PHRASE = {"A is better": "better than", "A is worse": "worse than",
          "not distinguishable": "not distinguishable from"}


def _findings(stats: dict, zones: dict, res: dict) -> list[str]:
    b = stats["b_value"]["raw"]
    dec = stats["declustering"]
    out = [
        f"**Magnitude statistics.** b-value {b['b']:.2f} (95% CI {b['ci_low']:.2f} to "
        f"{b['ci_high']:.2f}) for M >= {stats['analysis']['mc_used']} since "
        f"{stats['analysis']['start_year']}.",
        f"**Declustering.** Zaliapin-Ben-Zion keeps {dec['zbz']['n_independent']:,} "
        f"mainshocks and removes {dec['zbz']['fraction_removed']:.0%} of events as dependent.",
        f"**Zones.** HDBSCAN found {zones['n_zones']} regional zones; "
        f"{zones['noise_fraction_mainshocks']:.0%} of mainshocks are not assigned to any zone.",
    ]
    boot = res["bootstrap_test"]
    parts = []
    for key, name in [("smoothed_vs_expanding", "kernel-smoothed rate"),
                      ("nb_glm_vs_expanding", "NB GLM"), ("lightgbm_vs_expanding", "LightGBM")]:
        if key in boot:
            parts.append(f"{name} is {PHRASE[data.verdict(boot[key])]} the expanding-rate baseline")
    if parts:
        out.append("**Forecast skill (test period, month-block bootstrap).** "
                   + "; ".join(parts) + ".")
    return out


def render() -> None:
    ui.hero("Indonesian seismicity dashboard",
            "Catalog statistics, seismic zones and monthly mainshock forecasts for Indonesia "
            "(USGS ComCat).", kicker="SEISMICITY OF INDONESIA")
    st.caption(ui.DISCLAIMER)
    data.require("catalog_stats.json", "catalog_zones.parquet", "zones.json",
                 "forecast_results.json", "forecast_next.parquet")
    stats = data.load_json("catalog_stats.json")
    zones = data.load_json("zones.json")
    res, nxt, _ = data.load_forecast("zbz_mainshock")

    a, dec = stats["analysis"], stats["declustering"]["zbz"]
    c = st.columns(4)
    c[0].metric("Events M >= %.1f since %d" % (a["mc_used"], a["start_year"]), f"{a['n_events']:,}")
    c[1].metric("Independent mainshocks", f"{dec['n_independent']:,}")
    c[2].metric("Seismic zones", zones["n_zones"])
    c[3].metric(f"Expected mainshocks, {res['forecast_month']}",
                f"{res['forecast_total_mu']['expanding']:.0f}")

    cat = data.load_parquet("catalog_zones.parquet",
                            ["time", "latitude", "longitude", "depth", "mag", "zone"])
    left, right = st.columns([5, 3])
    with left, ui.card("map"):
        ui.section("Where earthquakes happen")
        m1, m2 = st.columns([2, 1])
        min_mag = m1.slider("Minimum magnitude", 4.5, 7.0, 5.0, 0.1)
        color_by = m2.radio("Color by", ["depth", "zone"], horizontal=True)
        sel = cat[cat["mag"] >= min_mag]
        st.plotly_chart(plots.events_map(sel, color_by), key="overview_map")
        ui.note(f"{len(sel):,} events; at most 6,000 are drawn (random sample if more). "
                "Marker size grows with magnitude.")
    with right:
        with ui.card("zonebar"):
            st.plotly_chart(plots.zone_bar_figure(zones["zones"]), key="overview_zones")
        with ui.card("depthclass"):
            st.plotly_chart(plots.depth_class_figure(cat), key="overview_depth")

    l2, r2 = st.columns(2)
    with l2, ui.card("yearly"):
        st.plotly_chart(plots.yearly_counts_figure(cat, "Events per year (analysis catalog)"),
                        key="overview_yearly")
    with r2, ui.card("totals"):
        st.plotly_chart(plots.model_totals_figure(res["forecast_total_mu"]), key="overview_totals")
        ui.note("Expected mainshocks over all active cells next month; the models agree "
                "closely on the total.")

    ui.section("Key findings")
    lines = _findings(stats, zones, res)
    cols = st.columns(2)
    for i, line in enumerate(lines):
        with cols[i % 2], ui.card(f"finding{i}"):
            st.markdown(line)

    with ui.card("guide"):
        ui.section("Where to go next")
        g = st.columns(3)
        g[0].markdown("**Exploratory analysis**  \nWhat the raw catalog looks like: time, "
                      "magnitude, depth, space and data quality.")
        g[1].markdown("**Catalog statistics**  \nCompleteness, b-value, declustering and "
                      "tests of the Poisson assumption.")
        g[2].markdown("**Seismic zones**  \nHDBSCAN zones with rates, depth and b-value.")
        g = st.columns(3)
        g[0].markdown("**Forecast**  \nMonthly counts per 1-degree cell, with evaluation.")
        g[1].markdown("**Live feed**  \nRecent earthquakes from the USGS feed.")
        g[2].markdown("**Methodology**  \nPipeline, data quality and limitations.")