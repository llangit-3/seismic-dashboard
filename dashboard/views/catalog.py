from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import data, plots, ui


def _completeness(stats: dict) -> None:
    mc = stats["mc_full"]
    st.plotly_chart(plots.fmd_figure(stats["fmd_full"], mc["mc"]), key="fmd")
    ui.note("Mc is the magnitude above which the catalog is complete. Whole-catalog Mc is "
            f"{mc['mc']} ({mc['method']}); it was lower in recent decades than before.")
    st.plotly_chart(plots.era_figure(stats["mc_eras"]), key="eras")
    eras = pd.DataFrame(stats["mc_eras"])[["era", "n", "maxc", "gft95", "mc", "method"]]
    ui.show_table(eras.rename(columns={"n": "events", "maxc": "MAXC", "gft95": "GFT 95%"}))
    ui.note(f"The analysis starts in {stats['analysis']['start_year']}, chosen so the catalog is "
            f"complete at M >= {stats['analysis']['mc_used']} and the b-value is stable.")


def _bvalue(stats: dict) -> None:
    bv = stats["b_value"]
    rows = [{"event set": k, "b": bv[k]["b"], "ci low": bv[k]["ci_low"],
             "ci high": bv[k]["ci_high"], "events": bv[k]["n"]}
            for k in ("raw", "gk", "zbz") if k in bv]
    names = {"raw": "All events", "gk": "Gardner-Knopoff mainshocks",
             "zbz": "Zaliapin-Ben-Zion mainshocks"}
    for r in rows:
        r["event set"] = names[r["event set"]]
    ui.show_table(pd.DataFrame(rows).round(3))
    st.plotly_chart(plots.b_vs_mc_figure(stats["b_vs_mc"]), key="bmc")
    ui.note("A flat curve means the b-value does not depend on the chosen cut-off, a sign "
            "that the catalog is complete above it. Intervals come from a bootstrap.")
    eras = pd.DataFrame(stats["mc_eras"])[["era", "b", "b_ci_low", "b_ci_high", "n_above_mc",
                                           "b_at_target", "b_at_target_low", "b_at_target_high"]]
    with st.expander("b-value by era (each era at its own Mc, and at the target magnitude)"):
        ui.show_table(eras.round(3))


def _declustering(stats: dict) -> None:
    d = stats["declustering"]
    c = st.columns(3)
    c[0].metric("Gardner-Knopoff: events kept", f"{d['gk']['n_independent']:,}",
                f"-{d['gk']['fraction_removed']:.0%}", delta_color="off")
    c[1].metric("Zaliapin-Ben-Zion: events kept", f"{d['zbz']['n_independent']:,}",
                f"-{d['zbz']['fraction_removed']:.0%}", delta_color="off")
    c[2].metric("ZBZ clusters", f"{d['zbz']['n_clusters']:,}")
    st.plotly_chart(plots.eta_hist_figure(d["zbz"]["eta_hist"], d["zbz"]["threshold"]),
                    key="eta")
    ui.note("Two modes are expected: clustered events (left) and background events (right). "
            "The threshold comes from a two-component Gaussian mixture.")
    series = {}
    for key, name in [("raw", "All events"), ("zbz", "ZBZ mainshocks"), ("gk", "GK mainshocks")]:
        mc = stats["tests"][key]["monthly_counts"]
        series[name] = pd.Series(mc.values(), index=pd.PeriodIndex(list(mc), freq="M")
                                 .to_timestamp(), dtype=float)
    st.plotly_chart(plots.rolling_counts_figure(series), key="rolling")


def _tests(stats: dict) -> None:
    rows = []
    names = {"raw": "All events", "gk": "GK mainshocks", "zbz": "ZBZ mainshocks"}
    for k, t in stats["tests"].items():
        rows.append({
            "event set": names[k], "events": t["n_events"],
            "dispersion index": round(t["dispersion"]["dispersion_index"], 2),
            "p (overdispersed)": ui.fmt_p(t["dispersion"]["p_overdispersed"]),
            "CV of inter-event times": round(t["interevent"]["cv"], 2),
            "p (exponential)": ui.fmt_p(t["interevent"]["p_value"]),
            "p (annual trend)": ui.fmt_p(t["annual_trend"]["p_value"]),
            "p (autocorrelation, lag 12)": ui.fmt_p(t["autocorrelation"]["ljung_box_lag12_p"])})
    ui.show_table(pd.DataFrame(rows))
    with st.expander("How to read these tests"):
        st.markdown(
            "- **Dispersion index** is the variance over the mean of monthly counts: 1 for a "
            "Poisson process, above 1 for clustered or over-dispersed counts.\n"
            "- **CV of inter-event times** is 1 for a Poisson process and above 1 when events "
            "come in bursts.\n"
            "- **Annual trend** (Kendall tau) checks for a long-term change in the yearly count.\n"
            "- **Autocorrelation** (Ljung-Box at lag 12) checks whether monthly counts depend on "
            "earlier months.\n\n"
            "Raw catalogs usually fail these tests because aftershocks cluster in time. After "
            "declustering, a Gardner-Knopoff series close to Poisson supports modelling the "
            "mainshocks with count distributions; remaining over-dispersion in the "
            "Zaliapin-Ben-Zion series is why the forecast also uses a Negative Binomial.")


def render() -> None:
    ui.page_header("Catalog statistics",
                   "Completeness, b-value, declustering and statistical tests of the "
                   "earthquake catalog.", kicker="STATISTICS")
    data.require("catalog_stats.json")
    stats = data.load_json("catalog_stats.json")
    t1, t2, t3, t4 = st.tabs(["Completeness", "b-value", "Declustering", "Process tests"])
    with t1:
        _completeness(stats)
    with t2:
        _bvalue(stats)
    with t3:
        _declustering(stats)
    with t4:
        _tests(stats)