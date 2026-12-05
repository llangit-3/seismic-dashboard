import argparse
import json

import pandas as pd

from src import config

MODELS = ["static", "expanding", "smoothed", "nb_glm", "lightgbm"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="zbz_mainshock", choices=["zbz_mainshock", "gk_mainshock"])
    args = ap.parse_args()
    suffix = "" if args.target == "zbz_mainshock" else "_gk"
    with open(config.DATA_PROCESSED / f"forecast_results{suffix}.json", encoding="utf-8") as f:
        r = json.load(f)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    pn = r["panel"]
    print(f"\n=== Panel (target: {r['target']}) ===")
    print(f"active cells {pn['n_active_cells']} of {pn['n_cells_total']}; rows {pn['rows']}")
    print(f"target events per split {pn['target_events']}")
    print(f"share of events inside active cells {pn['coverage_active_cells']}")
    print(f"zones with dummies {r['zone_levels']}; forecast month {r['forecast_month']}")

    sm = r["smoothing"]
    print("\n=== Smoothed baseline: selection on VALIDATION (Poisson mean log-lik) ===")
    print(f"expanding (no smoothing): {sm['expanding_poisson_loglik']:.5f}")
    tab = pd.DataFrame(sm["table"]).pivot(index="bandwidth", columns="weight",
                                          values="poisson_loglik")
    print(tab.round(5).to_string())
    print(f"selected: bandwidth {sm['best']['bandwidth']} cells, weight {sm['best']['weight']}")

    for split in ["valid", "test"]:
        rows = []
        for m in MODELS:
            x = r["metrics"][split][m]
            rows.append({"model": m, "events": x["n_events"], "alpha": x["alpha"],
                         "deviance": x["poisson_deviance"], "skill_vs_exp": x["deviance_skill_vs_expanding"],
                         "NB_ll": x["nb_loglik_mean"], "Pois_ll": x["poisson_loglik_mean"],
                         "MAE": x["mae"], "bias": x["bias_ratio"], "PIT_KS": x["pit"]["ks_stat"],
                         "PIT_p": x["pit"]["ks_p"]})
        print(f"\n=== Metrics: {split.upper()} ===")
        print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n=== Test: CSEP-style tests (reject at 2.5%) ===")
    rows = []
    for m in MODELS:
        c = r["csep"][m]
        rows.append({"model": m, "N_obs": c["n_obs"], "N_pred": round(c["n_pred"], 1),
                     "N_delta1": c["n_test"]["delta1"], "N_delta2": c["n_test"]["delta2"],
                     "N_pass": c["n_test"]["pass"], "L_gamma": c["l_test"]["gamma"],
                     "L_pass": c["l_test"]["pass"], "monthly_cov95": c["monthly_coverage_95"]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\n=== Test: paired month-block bootstrap of log-likelihood gain (A vs B) ===")
    rows = [{"pair": k, "gain/month": v["gain_per_month"], "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1],
             "gain/event": v["gain_per_event"], "P(gain>0)": v["p_gain_positive"]}
            for k, v in r["bootstrap_test"].items()]
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n=== Test calibration, smoothed baseline (deciles of predicted mean) ===")
    print(pd.DataFrame(r["calibration"]["smoothed"]).round(4).to_string(index=False))
    print("\n=== Test calibration, NB GLM (deciles of predicted mean) ===")
    print(pd.DataFrame(r["calibration"]["nb_glm"]).round(4).to_string(index=False))
    print("\n=== Test calibration, LightGBM ===")
    print(pd.DataFrame(r["calibration"]["lightgbm"]).round(4).to_string(index=False))

    print("\n=== NB GLM coefficients (month-clustered SE) ===")
    print(pd.DataFrame(r["glm_coefficients"]).round(4).to_string(index=False))
    print("\n=== LightGBM importance (gain share), rounds:", r["lgbm_rounds"], "===")
    print(pd.DataFrame(r["lgbm_importance"]).round(4).to_string(index=False))

    print("\n=== Next-month forecast ===")
    print("expected total events per model:", {k: round(v, 2) for k, v in r["forecast_total_mu"].items()})
    nxt = pd.read_parquet(config.DATA_PROCESSED / f"forecast_next{suffix}.parquet")
    top = nxt.sort_values("mu_smoothed", ascending=False).head(10)
    print(top[["lat_c", "lon_c", "zone", "mu_expanding", "mu_smoothed", "mu_nb_glm", "mu_lightgbm",
               "p_any_smoothed"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()