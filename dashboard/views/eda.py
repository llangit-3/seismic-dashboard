from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import data, plots, ui

QUALITY_COLUMNS = ["magError", "magNst", "nst", "gap", "dmin", "rms", "horizontalError",
                   "depthError", "status"]


def _filters(df: pd.DataFrame) -> pd.DataFrame:
    y0, y1 = int(df["year"].min()), int(df["year"].max())
    depth_max = int(max(100, df["depth"].max()))
    types = sorted(df["mag_type_group"].unique())
    with ui.card("eda_filters"):
        c = st.columns([1.3, 1.1, 1.1, 1.3])
        years = c[0].slider("Years", y0, y1, (y0, y1)) if y0 < y1 else (y0, y1)
        min_mag = c[1].slider("Minimum magnitude", 4.0, 7.0, 4.0, 0.1)
        depth = c[2].slider("Depth range (km)", 0, depth_max, (0, depth_max))
        chosen = c[3].multiselect("Magnitude type", types, default=types)
    keep = (df["year"].between(*years) & (df["mag"] >= min_mag - 1e-9)
            & df["depth"].between(*depth) & df["mag_type_group"].isin(chosen))
    return df[keep]


def _facts(df: pd.DataFrame) -> list[str]:
    out = []
    shallow = (df["depth"] < 70).mean()
    out.append(f"**Depth.** {shallow:.0%} of events are shallow (< 70 km); the rest sit on the "
               "dipping slabs of the subduction zones.")
    mw = df["mag_type_group"].eq("Mw")
    early, late = mw[df["year"] < 2010], mw[df["year"] >= 2010]
    if len(early) and len(late):
        out.append(f"**Magnitude type.** Mw is {early.mean():.0%} of events before 2010 and "
                   f"{late.mean():.0%} from 2010; the catalog mixes mb and Mw, which affects "
                   "completeness.")
    per_year = df.groupby("year").size()
    out.append(f"**Counts.** The busiest year is {int(per_year.idxmax())} with "
               f"{int(per_year.max()):,} events; the median is {int(per_year.median()):,} per year.")
    big = df.loc[df["mag"].idxmax()]
    place = f" near {big['place']}" if "place" in df.columns and isinstance(big.get("place"), str) else ""
    out.append(f"**Largest event.** M {big['mag']:.1f} in {int(big['year'])}{place}. "
               "It is kept: large events are real data, not outliers.")
    out.append("**Consequence for the analysis.** Completeness and magnitude type change over "
               "time, so the modelling uses M >= 4.5 from 2010 onward.")
    return out


def _tab_data(df: pd.DataFrame, full: pd.DataFrame) -> None:
    c = st.columns(5)
    c[0].metric("Events (filtered)", f"{len(df):,}", f"of {len(full):,}", delta_color="off")
    c[1].metric("Period", f"{df['year'].min()}-{df['year'].max()}")
    c[2].metric("Largest magnitude", f"{df['mag'].max():.1f}")
    c[3].metric("Median depth", f"{df['depth'].median():.0f} km")
    c[4].metric("Magnitude types", df["mag_type_group"].nunique())
    left, right = st.columns([1, 1])
    with left, ui.card("eda_facts"):
        ui.section("What the data shows", "Computed from the whole catalog, not the filter.")
        for line in _facts(full):
            st.markdown(f"- {line}")
    with right, ui.card("eda_describe"):
        ui.section("Summary statistics")
        desc = df[["mag", "depth"]].describe(percentiles=[0.25, 0.5, 0.75, 0.95]).T.round(2)
        desc.insert(0, "variable", ["magnitude", "depth (km)"])
        ui.show_table(desc.drop(columns=["count"]).reset_index(drop=True))
        types = df["mag_type_group"].value_counts().rename_axis("magnitude type").reset_index(name="events")
        types["share"] = (types["events"] / types["events"].sum()).map("{:.1%}".format)
        ui.show_table(types)
    with ui.card("eda_sample"):
        ui.section("Most recent events in the filter")
        cols = [c for c in ["time", "mag", "magType", "depth", "latitude", "longitude", "place"]
                if c in df.columns]
        st.dataframe(df.sort_values("time", ascending=False).head(200)[cols], hide_index=True,
                     height=260)


def _tab_time(df: pd.DataFrame) -> None:
    a, b = st.columns(2)
    with a, ui.card("eda_year"):
        st.plotly_chart(plots.yearly_counts_figure(df), key="eda_year_fig")
        ui.note("The count rises when networks improve: more small events become detectable.")
    with b, ui.card("eda_mtype"):
        st.plotly_chart(plots.magtype_share_figure(df), key="eda_mtype_fig")
        ui.note("The mb to Mw shift is one reason the completeness magnitude changes over time.")
    with ui.card("eda_big"):
        thr = st.slider("Minimum magnitude shown", 5.0, 7.5, 5.5, 0.1, key="eda_big_thr")
        st.plotly_chart(plots.mag_time_figure(df, thr), key="eda_big_fig")


def _tab_magnitude(df: pd.DataFrame) -> None:
    with ui.card("eda_mag"):
        st.plotly_chart(plots.mag_hist_figure(df), key="eda_mag_fig")
        ui.note("Counts fall by roughly a factor of 10 per magnitude unit (Gutenberg-Richter); "
                "the bend at low magnitude marks incompleteness, which is how Mc is found.")


def _tab_depth(df: pd.DataFrame) -> None:
    a, b = st.columns([3, 2])
    with a, ui.card("eda_depth"):
        st.plotly_chart(plots.depth_hist_figure(df), key="eda_depth_fig")
    with b, ui.card("eda_depthclass"):
        st.plotly_chart(plots.depth_class_figure(df), key="eda_depthclass_fig")
        ui.note("Depth classes: shallow below 70 km, intermediate 70 to 300 km, deep beyond.")
    c, d = st.columns(2)
    with c, ui.card("eda_xs_lon"):
        st.plotly_chart(plots.cross_section_figure(df, "longitude"), key="eda_xs_lon_fig")
    with d, ui.card("eda_xs_lat"):
        st.plotly_chart(plots.cross_section_figure(df, "latitude"), key="eda_xs_lat_fig")
    ui.note("Dipping bands in the cross-sections are subducting slabs; this is why zones are "
            "clustered in 3-D (latitude, longitude, depth) rather than on the map alone.")
    with ui.card("eda_dm"):
        st.plotly_chart(plots.depth_mag_figure(df), key="eda_dm_fig")


def _tab_space(df: pd.DataFrame) -> None:
    with ui.card("eda_density"):
        st.plotly_chart(plots.density_figure(df), key="eda_density_fig")
        ui.note("Kernel density of epicentres (at most 20,000 events are used). Seismicity "
                "follows the plate boundaries; the interior of the study box is quiet.")


def _tab_quality(df: pd.DataFrame) -> None:
    rep = data.load_json("cleaning_report.json")
    a, b = st.columns(2)
    with a, ui.card("eda_missing"):
        cols = [c for c in QUALITY_COLUMNS if c in df.columns]
        if cols:
            st.plotly_chart(plots.missing_figure(df[cols].isna().mean()), key="eda_missing_fig")
            ui.note("Quality columns are not used to remove events; they document how well "
                    "each event was recorded.")
        else:
            st.info("No quality columns in this catalog.")
    with b, ui.card("eda_cleaning"):
        ui.section("Cleaning steps", "From cleaning_report.json (src.clean).")
        if rep and rep.get("steps"):
            s = rep["summary"]
            st.metric("Rows kept", f"{s['rows_clean']:,}", f"-{s['rows_removed_total']:,} removed",
                      delta_color="off")
            ui.show_table(pd.DataFrame(rep["steps"]))
        else:
            st.info("Run `python -m src.clean` to create cleaning_report.json.")


def render() -> None:
    ui.hero("Exploratory analysis",
            "What the cleaned USGS catalog looks like, before declustering, clustering or "
            "forecasting. Use the filters to slice the data.", kicker="EDA")
    data.require("catalog_clean.parquet")
    full = data.load_parquet("catalog_clean.parquet")
    df = _filters(full)
    if df.empty:
        st.warning("No events match the filters.")
        return
    ui.note(f"{len(df):,} of {len(full):,} events selected.")
    tabs = st.tabs(["Data", "Time", "Magnitude", "Depth", "Space", "Data quality"])
    with tabs[0]:
        _tab_data(df, full)
    with tabs[1]:
        _tab_time(df)
    with tabs[2]:
        _tab_magnitude(df)
    with tabs[3]:
        _tab_depth(df)
    with tabs[4]:
        _tab_space(df)
    with tabs[5]:
        _tab_quality(df)