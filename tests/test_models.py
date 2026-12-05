import numpy as np
import pandas as pd

from src import config
from src.features import build_panel
from src.models import (baseline_expanding, baseline_static, choose_zone_levels, design_matrix,
                        estimate_alpha, fit_lgbm, fit_nb_glm)
from tests.synth import make_events

END = pd.Timestamp("2026-11-23 15:55:43", tz="UTC")


def _splits():
    p = build_panel(make_events(seed=5), "zbz_mainshock", 2010, END, config.TRAIN_END,
                    config.VALID_END)
    d = p.df
    return d[d.split == "train"], d[d.split == "valid"], d[d.split == "test"]


def test_estimate_alpha_recovers_dispersion():
    rng = np.random.default_rng(0)
    mu = rng.gamma(2.0, 0.5, size=200000) + 0.05
    for alpha in (0.2, 1.0):
        k = 1 / alpha
        y = rng.negative_binomial(k, k / (k + mu))
        assert abs(estimate_alpha(y, mu) - alpha) / alpha < 0.12
    y = rng.poisson(mu)
    assert estimate_alpha(y, mu) < 0.05


def test_design_matrix_columns_and_reference_zone():
    tr, _, _ = _splits()
    levels = choose_zone_levels(tr)
    X = design_matrix(tr, levels)
    assert X.columns[0] == "const"
    assert all(f"zone_{z}" in X.columns for z in levels)
    assert 0 not in levels and np.isfinite(X.to_numpy()).all()


def test_glm_fit_predict_and_beats_static_on_validation():
    tr, va, _ = _splits()
    m = fit_nb_glm(tr, choose_zone_levels(tr))
    mu = m.predict(va)
    assert (mu > 0).all() and len(mu) == len(va)
    assert m.alpha > 0
    assert {r["term"] for r in m.coef_table()} >= {"const", "log_exp_rate"}
    from src.evaluate import nb_logpmf
    ll = nb_logpmf(va["y"], mu, m.alpha).mean()
    ll_static = nb_logpmf(va["y"], baseline_static(va), m.alpha).mean()
    assert ll > ll_static - 0.02


def test_lgbm_fit_early_stopping_and_fixed_rounds():
    tr, va, te = _splits()
    levels = choose_zone_levels(tr)
    g = fit_lgbm(tr, levels, valid=va)
    mu = g.predict(te)
    assert (mu > 0).all() and 1 <= g.best_iteration <= 2000
    assert abs(mu.sum() / te["y"].sum() - 1) < 0.35
    imp = g.importance()
    assert abs(sum(r["gain_share"] for r in imp) - 1) < 1e-9
    g2 = fit_lgbm(tr, levels, n_rounds=30)
    assert g2.best_iteration == 30


def test_baselines_are_positive():
    tr, _, _ = _splits()
    assert (baseline_static(tr) > 0).all() and (baseline_expanding(tr) > 0).all()


def test_glm_has_finite_standard_errors_when_all_rows_have_a_zone():
    tr, _, _ = _splits()
    assert (tr["zone"] > 0).all()
    m = fit_nb_glm(tr, choose_zone_levels(tr))
    assert np.isfinite(m.bse.to_numpy()).all()
    assert len(m.zone_levels) < len(choose_zone_levels(tr))



def test_select_smoothing_returns_valid_setting_and_beats_or_matches_no_smoothing_grid():
    from src.features import SMOOTH_BANDWIDTHS
    from src.models import SMOOTH_WEIGHTS, baseline_smoothed, select_smoothing
    _, va, _ = _splits()
    sel = select_smoothing(va)
    assert sel["best"]["bandwidth"] in SMOOTH_BANDWIDTHS and sel["best"]["weight"] in SMOOTH_WEIGHTS
    assert len(sel["table"]) == len(SMOOTH_BANDWIDTHS) * len(SMOOTH_WEIGHTS)
    assert sel["best"]["poisson_loglik"] == max(r["poisson_loglik"] for r in sel["table"])
    mu = baseline_smoothed(va, sel["best"]["col"], sel["best"]["weight"])
    assert (mu > 0).all() and len(mu) == len(va)