from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data, plots, ui


def _depth_figure(depths: pd.Series, zone: int) -> go.Figure:
    fig = go.Figure(go.Histogram(x=depths, nbinsx=30, marker_color=plots.CAT[0],
                                 marker_line_width=0))
    fig.update_xaxes(title="Depth (km)")
    fig.update_yaxes(title="Mainshocks")
    return plots._layout(fig, title=f"Depth distribution, zone {zone}", height=300, bargap=0.06)


def render() -> None:
    ui.page_header("Seismic zones",
                   "Zones are density-based clusters (HDBSCAN) of declustered mainshocks in 3-D "
                   "(latitude, longitude, depth). Events outside any cluster belong to no zone.",kicker="CLUSTERING")
    data.require("catalog_zones.parquet", "zones.json")
    rep = data.load_json("zones.json")
    cat = data.load_parquet("catalog_zones.parquet",
                            ["time", "latitude", "longitude", "depth", "mag", "zone",
                             "zbz_mainshock", "place"])
    c = st.columns(4)
    c[0].metric("Zones", rep["n_zones"])
    c[1].metric("Mainshocks clustered", f"{1 - rep['noise_fraction_mainshocks']:.0%}")
    c[2].metric("All events within a zone", f"{rep['fraction_events_in_zone']:.0%}")
    c[3].metric("Assignment radius", f"{rep['assign_radius_km']:.0f} km")

    min_mag = st.slider("Minimum magnitude shown", 4.5, 7.0, 5.0, 0.1, key="zones_mag")
    st.plotly_chart(plots.events_map(cat[cat["mag"] >= min_mag], "zone"), key="zones_map")
    ui.note("The eight largest zones have their own color; any further zone is shown in gray.")

    z = pd.DataFrame(rep["zones"])
    table = pd.DataFrame({
        "zone": z["zone"], "mainshocks": z["n_mainshocks"],
        "rate per year": z["rate_per_year"].round(1),
        "rate 95% CI": [f"{a:.1f} to {b:.1f}" for a, b in zip(z["rate_ci_low"], z["rate_ci_high"])],
        "median depth (km)": z["depth_median"].round(0),
        "b": z["b"].round(2),
        "b 95% CI": [f"{a:.2f} to {b:.2f}" for a, b in zip(z["b_ci_low"], z["b_ci_high"])],
        "max magnitude": z["mag_max"].round(1), "M6+": z["n_m6plus"],
        "main places": [", ".join(p[:3]) if p else "" for p in z["top_places"]]})
    st.subheader("All zones")
    ui.show_table(table)

    st.subheader("Zone profile")
    zid = st.selectbox("Zone", z["zone"].tolist(),
                       format_func=lambda i: f"Zone {i}  ({int(z.loc[z['zone'] == i, 'n_mainshocks'].iloc[0])} mainshocks)")
    row = z[z["zone"] == zid].iloc[0]
    c = st.columns(3)
    c[0].metric("Rate (mainshocks per year)", f"{row['rate_per_year']:.1f}",
                f"95% CI {row['rate_ci_low']:.1f} to {row['rate_ci_high']:.1f}", delta_color="off")
    c[1].metric("b-value", f"{row['b']:.2f}",
                f"95% CI {row['b_ci_low']:.2f} to {row['b_ci_high']:.2f}", delta_color="off")
    c[2].metric("Depth, quartiles (km)", f"{row['depth_median']:.0f}",
                f"{row['depth_p25']:.0f} to {row['depth_p75']:.0f}", delta_color="off")
    sel = cat[(cat["zone"] == zid) & cat["zbz_mainshock"]]
    left, right = st.columns(2)
    left.plotly_chart(_depth_figure(sel["depth"], int(zid)), key="zone_depth")
    places = row["top_places"] if len(row["top_places"]) else ["n/a"]
    right.markdown("**Most frequent place names**")
    for p in places:
        right.markdown(f"- {p}")
    ui.note("Rates carry an exact Poisson interval. Intervals are slightly narrow because "
            "mainshocks still show mild over-dispersion.")
    with st.expander("Parameter search and selection rule"):
        st.write(f"Parameters used: `{rep['params']}`  ({rep['selection_rule']})")
        ui.show_table(pd.DataFrame(rep["search"]).round(3))
