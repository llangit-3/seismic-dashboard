from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from src import config
from src.catalog_stats import _jsonable, load_stats
from src.evaluate import (calibration_table, csep_tests, monthly_totals, nb_logpmf,
                          paired_month_bootstrap, prob_at_least_one, summary_metrics)
from src.features import build_panel
from src.models import (baseline_expanding, baseline_smoothed, baseline_static,
                        choose_zone_levels, estimate_alpha, fit_lgbm, fit_nb_glm,
                        select_smoothing)

LOG = logging.getLogger("forecast")
MODEL_NAMES = ["static", "expanding", "smoothed", "nb_glm", "lightgbm"]
BASELINE = "expanding"


def predict_all(df: pd.DataFrame, glm, gbm, smooth: dict) -> dict[str, np.ndarray]:
    return {"static": baseline_static(df), "expanding": baseline_expanding(df),
            "smoothed": baseline_smoothed(df, smooth["col"], smooth["weight"]),
            "nb_glm": glm.predict(df), "lightgbm": gbm.predict(df)}


def run(target_col: str = "zbz_mainshock", n_sim: int = 500, n_boot: int = 2000,
        save: bool = True) -> dict:
    stats = load_stats()
    start_year = int(stats["analysis"]["start_year"])
    end_time = pd.Timestamp(stats["analysis"]["end_time"])
    ev = pd.read_parquet(config.DATA_PROCESSED / "catalog_zones.parquet")
    LOG.info("Catalog: %d events, target %s has %d", len(ev), target_col, int(ev[target_col].sum()))

    panel = build_panel(ev, target_col, start_year, end_time, config.TRAIN_END, config.VALID_END)
    df, meta = panel.df, panel.meta
    tr, va = df[df["split"] == "train"], df[df["split"] == "valid"]
    te, fut = df[df["split"] == "test"], df[df["split"] == "future"]
    zone_levels = choose_zone_levels(tr)

    glm = fit_nb_glm(tr, zone_levels)
    gbm = fit_lgbm(tr, zone_levels, valid=va)
    smoothing = select_smoothing(va)
    smooth = smoothing["best"]
    mu = {s: predict_all(d, glm, gbm, smooth) for s, d in [("valid", va), ("test", te)]}

    alpha = {m: estimate_alpha(va["y"].to_numpy(), mu["valid"][m]) for m in MODEL_NAMES}
    results = {"target": target_col, "panel": meta, "alpha_valid": alpha,
               "zone_levels": zone_levels, "smoothing": smoothing, "metrics": {},
               "calibration": {}}
    for split, d in [("valid", va), ("test", te)]:
        y = d["y"].to_numpy()
        results["metrics"][split] = {m: summary_metrics(y, mu[split][m], alpha[m])
                                     for m in MODEL_NAMES}
        base_dev = results["metrics"][split][BASELINE]["poisson_deviance"]
        for m in MODEL_NAMES:
            dev = results["metrics"][split][m]["poisson_deviance"]
            results["metrics"][split][m]["deviance_skill_vs_expanding"] = 1.0 - dev / base_dev

    y_te, t_te = te["y"].to_numpy(), te["t"].to_numpy()
    results["calibration"] = {m: calibration_table(y_te, mu["test"][m], alpha[m])
                              for m in MODEL_NAMES}
    results["csep"] = {m: csep_tests(y_te, mu["test"][m], alpha[m], t_te, n_sim=n_sim,
                                     seed=config.RANDOM_SEED) for m in MODEL_NAMES}
    ll = {m: nb_logpmf(y_te, mu["test"][m], alpha[m]) for m in MODEL_NAMES}
    n_ev = float(y_te.sum())
    pairs = [("smoothed", BASELINE), ("nb_glm", BASELINE), ("lightgbm", BASELINE),
             ("nb_glm", "smoothed"), ("lightgbm", "smoothed"), ("lightgbm", "nb_glm"),
             (BASELINE, "static")]
    results["bootstrap_test"] = {f"{a}_vs_{b}": paired_month_bootstrap(
        ll[a], ll[b], t_te, n_ev, n_boot=n_boot, seed=config.RANDOM_SEED) for a, b in pairs}
    results["glm_coefficients"] = glm.coef_table()
    results["lgbm_importance"] = gbm.importance()
    results["lgbm_rounds"] = gbm.best_iteration

    obs = df[df["split"] != "future"].copy()
    fut = fut.copy()
    static_all = obs.groupby("cell")["y"].mean()
    fut["static_rate"] = fut["cell"].map(static_all).to_numpy()
    glm_f = fit_nb_glm(obs, zone_levels)
    gbm_f = fit_lgbm(obs, zone_levels, n_rounds=max(50, int(gbm.best_iteration * 1.2)))
    mu_f = predict_all(fut, glm_f, gbm_f, smooth)
    vt = pd.concat([va, te])
    alpha_f = {m: estimate_alpha(vt["y"].to_numpy(),
                                 np.r_[mu["valid"][m], mu["test"][m]]) for m in MODEL_NAMES}
    results["alpha_final"] = alpha_f
    results["forecast_month"] = meta["future_month"]

    nxt = fut[["cell", "iy", "ix", "lat_c", "lon_c", "zone", "month"]].copy()
    for m in MODEL_NAMES:
        nxt[f"mu_{m}"] = mu_f[m]
        nxt[f"p_any_{m}"] = prob_at_least_one(mu_f[m], alpha_f[m])
    results["forecast_total_mu"] = {m: float(mu_f[m].sum()) for m in MODEL_NAMES}

    ev_out = pd.concat([va.assign(split="valid"), te.assign(split="test")])[
        ["cell", "month", "split", "y"]].reset_index(drop=True)
    for m in MODEL_NAMES:
        ev_out[f"mu_{m}"] = np.r_[mu["valid"][m], mu["test"][m]]
    totals = monthly_totals(te["month"], y_te, mu["test"]["nb_glm"])
    results["monthly_totals_test"] = totals.assign(month=totals["month"].astype(str)).to_dict("records")

    if save:
        suffix = "" if target_col == "zbz_mainshock" else "_gk"
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.DATA_PROCESSED / f"forecast_results{suffix}.json", "w",
                  encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=_jsonable)
        ev_out.to_parquet(config.DATA_PROCESSED / f"forecast_eval{suffix}.parquet", index=False)
        nxt.to_parquet(config.DATA_PROCESSED / f"forecast_next{suffix}.parquet", index=False)
        gbm_f.booster.save_model(str(config.MODELS_DIR / f"lgbm{suffix}.txt"))
        LOG.info("Saved forecast outputs with suffix '%s'", suffix)
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Monthly earthquake-count forecast per grid cell")
    ap.add_argument("--target", default="zbz_mainshock",
                    choices=["zbz_mainshock", "gk_mainshock"])
    ap.add_argument("--n-sim", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    run(args.target, n_sim=args.n_sim, n_boot=args.n_boot)


if __name__ == "__main__":
    main()