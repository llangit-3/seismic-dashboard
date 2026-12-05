import numpy as np
import pandas as pd
from scipy import stats

from src.evaluate import (calibration_table, csep_tests, nb_logpmf, paired_month_bootstrap,
                          pit_summary, poisson_deviance, prob_at_least_one, randomized_pit,
                          summary_metrics)

RNG = np.random.default_rng(0)


def _sim(n=20000, alpha=0.5):
    mu = RNG.gamma(2.0, 0.3, size=n) + 0.02
    k = 1 / alpha
    y = RNG.negative_binomial(k, k / (k + mu))
    return y, mu


def test_deviance_zero_at_perfect_fit_and_positive_otherwise():
    y = np.array([0, 1, 2, 5.0])
    assert poisson_deviance(y, np.maximum(y, 1e-6)) < 1e-4
    assert poisson_deviance(y, np.full(4, 2.0)) > 0


def test_nb_logpmf_normalizes_and_matches_poisson_limit():
    mu = np.array([0.7])
    total = sum(np.exp(nb_logpmf(np.array([k]), mu, 0.8)) for k in range(200))
    assert abs(total[0] - 1) < 1e-9
    np.testing.assert_allclose(nb_logpmf(np.array([2]), mu, 1e-9),
                               stats.poisson.logpmf(2, 0.7), atol=1e-4)


def test_pit_uniform_when_calibrated_and_not_when_overdispersed_data_vs_poisson():
    y, mu = _sim()
    good = pit_summary(y, mu, 0.5)
    assert good["ks_p"] > 0.01
    bad = pit_summary(y, mu, 1e-6)
    assert bad["ks_stat"] > good["ks_stat"] * 2
    u = randomized_pit(y, mu, 0.5)
    assert u.min() >= 0 and u.max() <= 1


def test_nb_beats_poisson_loglik_on_overdispersed_data():
    y, mu = _sim()
    assert nb_logpmf(y, mu, 0.5).mean() > nb_logpmf(y, mu, 1e-6).mean()


def test_calibration_table_ratios_near_one():
    y, mu = _sim()
    tab = calibration_table(y, mu, 0.5)
    assert len(tab) == 10 and sum(r["n"] for r in tab) == len(y)
    assert all(0.8 < r["ratio"] < 1.25 for r in tab)
    assert all(abs(r["p0_pred"] - r["p0_obs"]) < 0.05 for r in tab)


def test_prob_at_least_one_range():
    p = prob_at_least_one(np.array([0.01, 1.0, 10.0]), 0.5)
    assert np.all(np.diff(p) > 0) and p.max() < 1


def test_csep_tests_pass_for_true_model_and_fail_for_biased_one():
    n_cell, n_month = 40, 50
    mu = np.tile(RNG.uniform(0.2, 1.0, n_cell), n_month)
    months = np.repeat(np.arange(n_month), n_cell)
    y = RNG.poisson(mu)
    ok = csep_tests(y, mu, 1e-6, months, n_sim=300, seed=1)
    assert ok["n_test"]["pass"] and ok["l_test"]["pass"]
    assert 0.85 <= ok["monthly_coverage_95"] <= 1.0
    bad = csep_tests(y, mu * 2.0, 1e-6, months, n_sim=300, seed=1)
    assert not bad["n_test"]["pass"]


def test_monthly_coverage_drops_when_months_share_a_common_shock():
    n_cell, n_month = 40, 60
    mu = np.tile(np.full(n_cell, 0.5), n_month)
    months = np.repeat(np.arange(n_month), n_cell)
    shock = np.repeat(RNG.gamma(2.0, 0.5, size=n_month), n_cell)
    y = RNG.poisson(mu * shock)
    out = csep_tests(y, mu, 1e-6, months, n_sim=300, seed=1)
    assert out["monthly_coverage_95"] < 0.9


def test_bootstrap_detects_real_gain_and_null():
    months = np.repeat(np.arange(40), 25)
    ll_b = RNG.normal(-1, 0.3, size=len(months))
    better = paired_month_bootstrap(ll_b + 0.05, ll_b, months, n_events=100, n_boot=500, seed=0)
    assert better["p_gain_positive"] > 0.99 and better["ci95"][0] > 0
    null = paired_month_bootstrap(ll_b + RNG.normal(0, 0.01, len(ll_b)), ll_b, months,
                                  n_events=100, n_boot=500, seed=0)
    assert null["ci95"][0] < 0 < null["ci95"][1]


def test_summary_metrics_keys():
    y, mu = _sim(2000)
    m = summary_metrics(y, mu, 0.5)
    assert {"poisson_deviance", "nb_loglik_mean", "bias_ratio", "pit"} <= set(m)
    assert 0.9 < m["bias_ratio"] < 1.1