from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import data, plots, ui

PHRASE = {"A is better": "better than", "A is worse": "worse than",
          "not distinguishable": "not distinguishable from"}


def _findings(stats: dict, zones: dict, res: dict) -> list[tuple[str, str]]:
    b = stats["b_value"]["raw"]
    dec = stats["declustering"]
    out = [
        ("Magnitude statistics",
         f"b-value {b['b']:.2f} (95% CI {b['ci_low']:.2f} to {b['ci_high']:.2f}) for "
         f"M >= {stats['analysis']['mc_used']} since {stats['analysis']['start_year']}."),
        ("Declustering",
         f"Zaliapin-Ben-Zion keeps {dec['zbz']['n_independent']:,} mainshocks and removes "
         f"{dec['zbz']['fraction_removed']:.0%} of events as dependent."),
        ("Zones",
         f"HDBSCAN found {zones['n_zones']} regional zones; "
         f"{zones['noise_fraction_mainshocks']:.0%} of mainshocks are not assigned to any zone."),
    ]
    boot = res["bootstrap_test"]
    parts = []
    for key, name in [("smoothed_vs_expanding", "kernel-smoothed rate"),
                      ("nb_glm_vs_expanding", "NB GLM"), ("lightgbm_vs_expanding", "LightGBM")]:
        if key in boot:
            parts.append(f"{name} is {PHRASE[data.verdict(boot[key])]} the expanding-rate baseline")
    if parts:
        out.append(("Forecast skill (test period)", "; ".join(parts) + ". "
                    "Paired month-block bootstrap."))
    return out


def render() -> None:
    ui.page_header("Indonesian seismicity dashboard",
                   "Catalog statistics, seismic zones and monthly mainshock forecasts for "
                   "Indonesia (USGS ComCat).", disclaimer=True)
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

    st.subheader("Where earthquakes happen")
    cat = data.load_parquet("catalog_zones.parquet",
                            ["time", "latitude", "longitude", "depth", "mag", "zone"])
    left, right = st.columns([2, 1])
    min_mag = left.slider("Minimum magnitude", 4.5, 7.0, 5.0, 0.1)
    color_by = right.radio("Color by", ["depth", "zone"], horizontal=True)
    sel = cat[cat["mag"] >= min_mag]
    st.plotly_chart(plots.events_map(sel, color_by), key="overview_map")
    ui.note(f"{len(sel):,} events; at most 6,000 are drawn (random sample if more). "
            "Marker size grows with magnitude.")

    st.subheader("Key findings")
    ui.card_grid(_findings(stats, zones, res), cols=2)
