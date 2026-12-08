from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import data, plots, ui

LABELS = plots.MODEL_LABELS
PAIR_NAMES = {
    "smoothed_vs_expanding": "Smoothed vs Expanding", "nb_glm_vs_expanding": "NB GLM vs Expanding",
    "lightgbm_vs_expanding": "LightGBM vs Expanding", "nb_glm_vs_smoothed": "NB GLM vs Smoothed",
    "lightgbm_vs_smoothed": "LightGBM vs Smoothed", "lightgbm_vs_nb_glm": "LightGBM vs NB GLM",
    "expanding_vs_static": "Expanding vs Static"}
VERDICT_TEXT = {"A is better": "first model better", "A is worse": "first model worse",
                "not distinguishable": "no clear difference"}


def _next_month(res: dict, nxt: pd.DataFrame, model: str) -> None:
    alpha = res["alpha_final"][model]
    nxt = nxt.assign(mu=nxt[f"mu_{model}"], p_any=nxt[f"p_any_{model}"])
    c = st.columns(3)
    c[0].metric(f"Expected events in active cells, {res['forecast_month']}", f"{nxt['mu'].sum():.1f}")
    c[1].metric("Highest cell probability", f"{nxt['p_any'].max():.0%}")
    c[2].metric("Active cells", len(nxt))

    value = st.radio("Map shows", ["Expected number of events", "Probability of at least one event"],
                     horizontal=True)
    col, lab = ("mu", "Expected events") if value.startswith("Expected") else ("p_any", "P(N >= 1)")
    prefix = "mu_" if col == "mu" else "p_any_"
    shared_max = float(max(nxt[f"{prefix}{m}"].max() for m in LABELS if f"mu_{m}" in nxt.columns))
    st.plotly_chart(plots.forecast_map(nxt, col, lab, vmax=shared_max), key="fc_map")
    ui.note("The color scale is shared by all models, so maps of different models are "
            "directly comparable.")
    ui.note("Counts are independent mainshocks of M >= 4.5 per 1-degree cell for the whole "
            "calendar month. The month may already be partly over; see the Live page.")

    top = nxt.sort_values("mu", ascending=False).head(15).reset_index(drop=True)
    st.subheader("Highest-rate cells")
    ui.show_table(pd.DataFrame({
        "cell centre": [f"{la:.1f}, {lo:.1f}" for la, lo in zip(top["lat_c"], top["lon_c"])],
        "zone": top["zone"], "expected events": top["mu"].round(2),
        "P(at least one)": (top["p_any"] * 100).round(0).astype(int).astype(str) + "%"}))
    idx = st.selectbox("Inspect a cell", top.index,
                       format_func=lambda i: f"{top.loc[i, 'lat_c']:.1f}, {top.loc[i, 'lon_c']:.1f} "
                                             f"(zone {top.loc[i, 'zone']})")
    st.plotly_chart(plots.nb_pmf_figure(float(top.loc[idx, "mu"]), alpha,
                                        float(top.loc[idx, "p_any"])), key="fc_pmf")
    ui.note(f"Negative Binomial with dispersion alpha = {alpha:.3f} "
            "(alpha near 0 means Poisson).")


def _evaluation(res: dict, ev: pd.DataFrame, model: str) -> None:
    split = st.radio("Period", ["test", "valid"], horizontal=True,
                     format_func=lambda s: {"test": "Test (2022 onwards, untouched)",
                                            "valid": "Validation (2019-2021, used for tuning)"}[s])
    rows = []
    for m, x in res["metrics"][split].items():
        rows.append({"model": LABELS.get(m, m), "events": x["n_events"],
                     "Poisson deviance": round(x["poisson_deviance"], 4),
                     "skill vs expanding": f"{x['deviance_skill_vs_expanding']:+.1%}",
                     "NB log-lik / row": round(x["nb_loglik_mean"], 4),
                     "bias (pred / obs)": round(x["bias_ratio"], 3),
                     "PIT KS p": ui.fmt_p(x["pit"]["ks_p"])})
    ui.show_table(pd.DataFrame(rows))
    ui.note("Lower deviance is better. Skill is the relative change in deviance against the "
            "expanding-rate baseline (negative = worse). A PIT KS p-value that is not small "
            "means the predictive distribution is statistically calibrated.")

    st.subheader("Is any model better than the baseline?")
    boot = res["bootstrap_test"]
    st.plotly_chart(plots.bootstrap_forest(boot, PAIR_NAMES), key="fc_boot")
    ui.note("Green: first model better. Red: first model worse. Grey: no clear difference "
            "(the interval contains 0).")
    ui.show_table(pd.DataFrame([{
        "comparison (A vs B)": PAIR_NAMES.get(k, k), "gain per month": round(v["gain_per_month"], 3),
        "95% CI": f"{v['ci95'][0]:.3f} to {v['ci95'][1]:.3f}",
        "P(A better)": f"{v['p_gain_positive']:.0%}",
        "reading": VERDICT_TEXT[data.verdict(v)]} for k, v in boot.items()]))
    ui.note("Months are resampled as blocks because cells in one month are correlated. An "
            "interval that contains 0 means the two models cannot be told apart.")

    st.subheader(f"Calibration and totals: {LABELS[model]}")
    left, right = st.columns(2)
    left.plotly_chart(plots.calibration_figure(res["calibration"][model], model), key="fc_cal")
    d = ev[ev["split"] == "test"].groupby("month", as_index=False).agg(
        obs=("y", "sum"), pred=(f"mu_{model}", "sum"))
    d["month"] = d["month"].astype(str)
    right.plotly_chart(plots.monthly_totals_figure(d.to_dict("records"), LABELS[model]),
                       key="fc_tot")
    with st.expander("Calibration table"):
        ui.show_table(pd.DataFrame(res["calibration"][model]).round(4))

    st.subheader("CSEP-style consistency tests (test period)")
    c = res["csep"]
    ui.show_table(pd.DataFrame([{
        "model": LABELS.get(m, m), "observed": int(x["n_obs"]), "predicted": round(x["n_pred"], 0),
        "N-test": "pass" if x["n_test"]["pass"] else "reject",
        "L-test": "pass" if x["l_test"]["pass"] else "reject",
        "monthly totals inside 95% range": f"{x['monthly_coverage_95']:.0%}"}
        for m, x in c.items()]))
    with st.expander("How to read the consistency tests"):
        st.markdown(
            "Catalogs are simulated from each forecast. The **N-test** compares the observed "
            "total with the simulated totals, the **L-test** compares the observed joint "
            "likelihood with the simulated ones; both reject at the 2.5% level in the tails. "
            "The last column should be close to 95%. These tests treat cells as independent, so "
            "they are optimistic when events in different cells are correlated.")


def _details(res: dict) -> None:
    st.subheader("Negative Binomial dispersion")
    ui.show_table(pd.DataFrame({"model": [LABELS.get(m, m) for m in res["alpha_valid"]],
                                "alpha (validation)": [round(a, 3) for a in res["alpha_valid"].values()],
                                "alpha (final)": [round(a, 3) for a in res["alpha_final"].values()]}))
    st.subheader("NB GLM coefficients")
    ui.show_table(pd.DataFrame(res["glm_coefficients"]).round(3))
    ui.note("Standard errors are clustered by month. rate_ratio is exp(coef). Zone terms "
            "compare each zone with the reference group.")
    st.subheader("LightGBM")
    st.plotly_chart(plots.importance_figure(res["lgbm_importance"]), key="fc_imp")
    st.subheader("Kernel-smoothed baseline")
    sm = res["smoothing"]
    st.write(f"Selected on the validation period: bandwidth {sm['best']['bandwidth']:g} cells, "
             f"weight {sm['best']['weight']:g}.")
    tab = pd.DataFrame(sm["table"]).pivot(index="bandwidth", columns="weight",
                                          values="poisson_loglik").round(5)
    st.dataframe(tab)
    ui.note(f"Mean Poisson log-likelihood on validation. Expanding rate without smoothing: "
            f"{sm['expanding_poisson_loglik']:.5f}.")


def render() -> None:
    ui.page_header("Forecast",
                   "Monthly mainshock counts per 1-degree cell, with model comparison and "
                   "calibration checks.", disclaimer=True,kicker="FORECAST")
    data.require("forecast_results.json", "forecast_next.parquet", "forecast_eval.parquet")
    targets = data.available_targets()
    c = st.columns(2)
    target = c[0].selectbox("Event definition", targets, format_func=data.TARGETS.get)
    res, nxt, ev = data.load_forecast(target)
    models = [m for m in LABELS if f"mu_{m}" in nxt.columns]
    model = c[1].selectbox("Model", models, index=models.index("expanding"),
                           format_func=LABELS.get,
                           help="The expanding-rate baseline is the recommended forecast; the "
                                "others are shown for comparison.")
    t1, t2, t3 = st.tabs(["Next month", "Evaluation", "Model details"])
    with t1:
        _next_month(res, nxt, model)
    with t2:
        _evaluation(res, ev, model)
    with t3:
        _details(res)
