from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import data, ui

PIPELINE = [
    ("01 · Data",
     "USGS ComCat earthquakes (FDSN API) inside latitude -11 to 6 and longitude 95 to 141, "
     "downloaded from 1990 at M >= 4.0, in windows that respect the API row limit."),
    ("02 · Cleaning",
     "Explicit, counted rules (valid coordinates, depth range, duplicates, event type). "
     "No statistical outlier removal."),
    ("03 · Completeness and b-value",
     "Mc by maximum curvature and goodness-of-fit; b-value by Aki-Utsu maximum likelihood with "
     "bin correction, Shi-Bolt standard errors and bootstrap intervals. The analysis catalog is "
     "M >= 4.5 from 2010, where completeness and the b-value are stable."),
    ("04 · Declustering",
     "Gardner-Knopoff windows and Zaliapin-Ben-Zion nearest-neighbour clustering (threshold "
     "from a Gaussian mixture; the largest event of each cluster is the mainshock)."),
    ("05 · Zones",
     "HDBSCAN on hypocentres in 3-D Cartesian kilometres (radius = Earth radius - depth), "
     "parameters chosen by cluster count, noise, silhouette and resampling stability."),
    ("06 · Forecast",
     "Counts of mainshocks per 1-degree cell and month. Features use only past months. Models: "
     "static rate, expanding rate, kernel-smoothed rate, Negative Binomial GLM, LightGBM. "
     "Time-based split: train to 2018, validation 2019-2021, test 2022 onwards. Evaluation with "
     "proper scores, calibration, CSEP-style tests and a paired month-block bootstrap."),
]


def _data_quality() -> None:
    rep = data.load_json("cleaning_report.json")
    if rep is None:
        st.info("Run `python -m src.clean` to create the cleaning report.")
        return
    s = rep["summary"]
    c = st.columns(4)
    c[0].metric("Rows downloaded", f"{s['rows_raw']:,}")
    c[1].metric("Rows after cleaning", f"{s['rows_clean']:,}")
    c[2].metric("Removed", f"{s['rows_removed_total']:,}")
    c[3].metric("Magnitude range", f"{s['mag_min']:.1f} to {s['mag_max']:.1f}")
    steps = pd.DataFrame(rep["steps"])[["step", "rows_before", "rows_after", "removed",
                                        "modified", "reason"]]
    ui.show_table(steps)
    ui.note("Only physically invalid rows are removed. Large magnitudes are never treated as "
            "outliers: earthquake sizes are heavy-tailed, so the largest events are real signal.")
    groups = pd.DataFrame({"magnitude type": list(s["mag_type_groups"]),
                           "events": list(s["mag_type_groups"].values())})
    st.subheader("Magnitude types in the clean catalog")
    ui.show_table(groups)
    ui.note("Magnitude types (mb, Mw, ML, ...) are not converted to a common scale; this mixture "
            "is a known limitation.")


def render() -> None:
    ui.page_header("Methodology and data quality",
                   "How the data was collected, cleaned, modelled and evaluated.", kicker="METHODS")
    t1, t2, t3, t4 = st.tabs(["Pipeline", "Data quality", "Limitations", "Further reading"])
    with t1:
        ui.card_grid(PIPELINE, cols=2)
    with t2:
        _data_quality()
    with t3:
        st.markdown("""
- The study box is a rectangle, not the national boundary; it includes parts of neighbouring
  countries and open ocean.
- Magnitude types are mixed (mostly mb, some Mw); the b-value depends on the magnitude scale.
- Zone labels come from clustering the whole 2010-2026 catalog, so zone membership carries a
  mild look-ahead into the forecast experiment (the panel uses each cell's majority zone from
  the training period only).
- Zones leave gaps; some mainshocks belong to no zone.
- Poisson rate intervals are slightly narrow because mainshocks are mildly over-dispersed.
- Tests that treat cells as independent are optimistic when cells are correlated.
- Only cells with at least one training-period mainshock are forecast; a small share of later
  events falls outside these cells.
- On this catalog no learned model reliably beat the long-term expanding rate; see the
  Forecast page for the evidence.
""")
    with t4:
        st.markdown("""
- Gutenberg and Richter: frequency-magnitude relation.
- Aki (1965) and Utsu (1965): maximum-likelihood b-value; Shi and Bolt (1982): its standard error.
- Woessner and Wiemer (2005): magnitude of completeness estimation.
- Gardner and Knopoff (1974): window-based declustering.
- Zaliapin and Ben-Zion (2013): nearest-neighbour clustering of earthquakes.
- Cameron and Trivedi: regression analysis of count data (Negative Binomial dispersion test).
- Schorlemmer, Gerstenberger, Wiemer, Jackson and Rhoades (2007), Zechar et al. (2010): CSEP
  evaluation of earthquake forecasts.
- Helmstetter, Kagan and Jackson (2007): smoothed-seismicity forecasts.
""")