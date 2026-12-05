from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.models import ALPHA_MIN, MU_FLOOR


def _nb_params(mu: np.ndarray, alpha: float):
    alpha = max(float(alpha), ALPHA_MIN)
    mu = np.maximum(np.asarray(mu, float), MU_FLOOR)
    n = 1.0 / alpha
    return n, n / (n + mu)


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    y = np.asarray(y, float)
    mu = np.maximum(np.asarray(mu, float), MU_FLOOR)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return float(2.0 * np.mean(term - (y - mu)))


def nb_logpmf(y: np.ndarray, mu: np.ndarray, alpha: float) -> np.ndarray:
    n, p = _nb_params(mu, alpha)
    return stats.nbinom.logpmf(np.asarray(y), n, p)


def poisson_logpmf(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return stats.poisson.logpmf(np.asarray(y), np.maximum(np.asarray(mu, float), MU_FLOOR))


def prob_at_least_one(mu: np.ndarray, alpha: float) -> np.ndarray:
    n, p = _nb_params(mu, alpha)
    return 1.0 - stats.nbinom.pmf(0, n, p)


def randomized_pit(y: np.ndarray, mu: np.ndarray, alpha: float, seed: int = 0) -> np.ndarray:
    n, p = _nb_params(mu, alpha)
    y = np.asarray(y)
    upper = stats.nbinom.cdf(y, n, p)
    lower = stats.nbinom.cdf(y - 1, n, p)
    v = np.random.default_rng(seed).uniform(size=len(y))
    return lower + v * (upper - lower)


def pit_summary(y, mu, alpha, seed: int = 0) -> dict:
    u = randomized_pit(y, mu, alpha, seed)
    ks = stats.kstest(u, "uniform")
    hist, _ = np.histogram(u, bins=10, range=(0, 1))
    return {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
            "hist": (hist / len(u)).round(4).tolist()}


def summary_metrics(y: np.ndarray, mu: np.ndarray, alpha: float, seed: int = 0) -> dict:
    y = np.asarray(y, float)
    return {
        "n_rows": int(len(y)), "n_events": int(y.sum()), "alpha": float(alpha),
        "poisson_deviance": poisson_deviance(y, mu),
        "nb_loglik_mean": float(np.mean(nb_logpmf(y, mu, alpha))),
        "poisson_loglik_mean": float(np.mean(poisson_logpmf(y, mu))),
        "mae": float(np.mean(np.abs(y - mu))),
        "bias_ratio": float(np.sum(mu) / max(np.sum(y), 1.0)),
        "pit": pit_summary(y, mu, alpha, seed),
    }


def calibration_table(y: np.ndarray, mu: np.ndarray, alpha: float, n_bins: int = 10) -> list[dict]:
    y = np.asarray(y, float)
    mu = np.maximum(np.asarray(mu, float), MU_FLOOR)
    bins = pd.qcut(pd.Series(mu).rank(method="first"), n_bins, labels=False)
    n, p = _nb_params(mu, alpha)
    p0 = stats.nbinom.pmf(0, n, p)
    rows = []
    for b in range(int(bins.max()) + 1):
        m = (bins == b).to_numpy()
        rows.append({"bin": b + 1, "n": int(m.sum()), "mean_pred": float(mu[m].mean()),
                     "mean_obs": float(y[m].mean()),
                     "ratio": float(y[m].mean() / mu[m].mean()),
                     "p0_pred": float(p0[m].mean()), "p0_obs": float((y[m] == 0).mean()),
                     "events": int(y[m].sum())})
    return rows


def monthly_totals(months: pd.Series, y: np.ndarray, mu: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"month": np.asarray(months), "obs": np.asarray(y, float),
                      "pred": np.asarray(mu, float)})
    return d.groupby("month", as_index=False).sum()


def csep_tests(y: np.ndarray, mu: np.ndarray, alpha: float, month_idx: np.ndarray,
               n_sim: int = 500, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n, p = _nb_params(mu, alpha)
    order = np.argsort(np.asarray(month_idx), kind="stable")
    y, p, mi = y[order], p[order], np.asarray(month_idx)[order]
    sims = rng.negative_binomial(n, p, size=(n_sim, len(y)))
    n_obs, n_sim_tot = float(y.sum()), sims.sum(axis=1)
    ll_obs = float(stats.nbinom.logpmf(y, n, p).sum())
    ll_sim = stats.nbinom.logpmf(sims, n, p).sum(axis=1)
    starts = np.r_[0, np.nonzero(np.diff(mi))[0] + 1]
    sim_m = np.add.reduceat(sims, starts, axis=1)
    obs_m = np.add.reduceat(y, starts)
    lo, hi = np.percentile(sim_m, [2.5, 97.5], axis=0)
    d1, d2 = float(np.mean(n_sim_tot >= n_obs)), float(np.mean(n_sim_tot <= n_obs))
    gamma = float(np.mean(ll_sim <= ll_obs))
    return {
        "n_sim": n_sim, "n_obs": n_obs, "n_pred": float(np.mean(n_sim_tot)),
        "n_test": {"delta1": d1, "delta2": d2, "pass": bool(min(d1, d2) >= 0.025)},
        "l_test": {"gamma": gamma, "pass": bool(gamma >= 0.025)},
        "monthly_coverage_95": float(np.mean((obs_m >= lo) & (obs_m <= hi))),
        "n_months": int(len(starts)),
    }


def paired_month_bootstrap(ll_a: np.ndarray, ll_b: np.ndarray, month_idx: np.ndarray,
                           n_events: float, n_boot: int = 2000, seed: int = 0) -> dict:
    d = pd.Series(np.asarray(ll_a) - np.asarray(ll_b)).groupby(np.asarray(month_idx)).sum()
    g = d.to_numpy()
    rng = np.random.default_rng(seed)
    boots = g[rng.integers(0, len(g), size=(n_boot, len(g)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_months": int(len(g)), "gain_per_month": float(g.mean()),
            "ci95": [float(lo), float(hi)], "gain_per_event": float(g.sum() / max(n_events, 1.0)),
            "p_gain_positive": float(np.mean(boots > 0))}