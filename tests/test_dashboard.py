import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data, plots
from tests.synth_artifacts import build


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    from src import config
    dest = tmp_path_factory.mktemp("artifacts")
    saved = (config.DATA_PROCESSED, config.MODELS_DIR, config.ZONE_PARAMS)
    build(dest)
    yield dest
    config.DATA_PROCESSED, config.MODELS_DIR, config.ZONE_PARAMS = saved


def _page(module: str) -> AppTest:
    at = AppTest.from_string(f"from dashboard.views import {module}\n{module}.render()",
                             default_timeout=90)
    return at.run()


@pytest.mark.parametrize("module", ["overview", "eda", "catalog", "zones", "forecast", "methods"])
def test_pages_render_without_errors(artifacts, module):
    at = _page(module)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.title) == 1


def test_overview_shows_key_findings(artifacts):
    at = _page("overview")
    text = " ".join(m.value for m in at.markdown)
    assert "Magnitude statistics" in text and "Forecast skill" in text
    assert len(at.metric) == 4


def test_forecast_page_switches_model_and_target(artifacts):
    at = _page("forecast")
    assert [s.label for s in at.selectbox][:2] == ["Event definition", "Model"]
    at.selectbox[1].select("lightgbm").run()
    assert not at.exception, [e.value for e in at.exception]
    at.selectbox[0].select("gk_mainshock").run()
    assert not at.exception, [e.value for e in at.exception]


def test_zones_page_zone_selection(artifacts):
    at = _page("zones")
    at.selectbox[0].select_index(len(at.selectbox[0].options) - 1).run()
    assert not at.exception, [e.value for e in at.exception]


def test_pages_ask_for_missing_files(tmp_path, monkeypatch):
    from src import config
    monkeypatch.setattr(config, "DATA_PROCESSED", tmp_path)
    at = _page("overview")
    assert not at.exception
    assert at.error and "missing" in at.error[0].value
    assert any("src.catalog_stats" in c.value for c in at.code)


def test_live_page_handles_network_failure(artifacts, monkeypatch):
    from dashboard.views import live

    def boom(period):
        raise ConnectionError("offline")

    monkeypatch.setattr(live, "_recent", boom)
    at = _page("live")
    assert not at.exception, [e.value for e in at.exception]
    assert any("could not be reached" in w.value for w in at.warning)


def test_live_page_with_events(artifacts, monkeypatch):
    from dashboard.views import live
    now = pd.Timestamp.now(tz="UTC")
    df = pd.DataFrame({"id": ["a", "b"], "time": [now, now - pd.Timedelta(hours=3)],
                       "latitude": [-6.0, 1.0], "longitude": [105.0, 126.0],
                       "depth": [10.0, 50.0], "mag": [5.1, 4.8], "place": ["x", "y"]})
    monkeypatch.setattr(live, "_recent", lambda period: df)
    at = _page("live")
    assert not at.exception, [e.value for e in at.exception]
    assert at.metric[0].value == "2"


def test_verdict_rules():
    assert data.verdict({"ci95": [0.1, 0.5]}) == "A is better"
    assert data.verdict({"ci95": [-0.5, -0.1]}) == "A is worse"
    assert data.verdict({"ci95": [-0.1, 0.4]}) == "not distinguishable"


def test_plot_builders_return_figures(artifacts):
    stats = data.load_json("catalog_stats.json")
    res, nxt, ev = data.load_forecast("zbz_mainshock")
    figs = [plots.fmd_figure(stats["fmd_full"], 4.5), plots.b_vs_mc_figure(stats["b_vs_mc"]),
            plots.era_figure(stats["mc_eras"]),
            plots.eta_hist_figure(stats["declustering"]["zbz"]["eta_hist"],
                                  stats["declustering"]["zbz"]["threshold"]),
            plots.calibration_figure(res["calibration"]["expanding"], "expanding"),
            plots.bootstrap_forest(res["bootstrap_test"]),
            plots.monthly_totals_figure(res["monthly_totals_test"], "NB GLM"),
            plots.nb_pmf_figure(0.8, 0.2, 0.5), plots.importance_figure(res["lgbm_importance"]),
            plots.forecast_map(nxt.assign(mu=nxt["mu_expanding"]), "mu", "Expected")]
    assert all(len(f.data) >= 1 for f in figs)


def test_cells_geojson_ids_match_cells(artifacts):
    _, nxt, _ = data.load_forecast("zbz_mainshock")
    gj = plots.cells_geojson(nxt)
    assert [f["id"] for f in gj["features"]] == nxt["cell"].astype(int).astype(str).tolist()
    ring = gj["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and len(ring) == 5
    
def test_eda_tabs_and_filters(artifacts):
    at = _page("eda")
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 6
    at.slider[1].set_value(5.0).run()                  # minimum magnitude
    assert not at.exception, [e.value for e in at.exception]


def test_new_figures_build(artifacts):
    df = data.load_parquet("catalog_clean.parquet")
    for fig in (plots.yearly_counts_figure(df), plots.magtype_share_figure(df),
                plots.mag_hist_figure(df), plots.depth_hist_figure(df),
                plots.depth_class_figure(df), plots.depth_mag_figure(df),
                plots.cross_section_figure(df, "latitude"), plots.mag_time_figure(df),
                plots.density_figure(df)):
        assert len(fig.data) >= 1