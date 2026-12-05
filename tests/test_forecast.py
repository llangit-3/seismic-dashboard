import json

import numpy as np
import pandas as pd

from src import config, forecast
from tests.synth import make_events


def _prepare(tmp_path, monkeypatch, clustered=True):
    monkeypatch.setattr(config, "DATA_PROCESSED", tmp_path)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    make_events(seed=7, clustered=clustered).to_parquet(tmp_path / "catalog_zones.parquet")
    with open(tmp_path / "catalog_stats.json", "w") as f:
        json.dump({"analysis": {"start_year": 2010, "end_time": "2026-11-23 15:55:43+00:00"}}, f)


def test_run_end_to_end(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    r = forecast.run("zbz_mainshock", n_sim=100, n_boot=200)
    for name in ["forecast_results.json", "forecast_eval.parquet", "forecast_next.parquet"]:
        assert (tmp_path / name).exists()
    assert (tmp_path / "models" / "lgbm.txt").exists()
    te = r["metrics"]["test"]
    assert set(te) == set(forecast.MODEL_NAMES)
    assert te["expanding"]["deviance_skill_vs_expanding"] == 0

    assert te["nb_glm"]["deviance_skill_vs_expanding"] > -0.05
    assert te["lightgbm"]["deviance_skill_vs_expanding"] > -0.08

    assert r["alpha_valid"]["nb_glm"] > 0.05
    nxt = pd.read_parquet(tmp_path / "forecast_next.parquet")
    assert len(nxt) == r["panel"]["n_active_cells"] and (nxt["mu_nb_glm"] > 0).all()
    assert nxt["p_any_nb_glm"].between(0, 1).all()
    assert r["forecast_month"] == "2026-11"
    assert {"best", "table", "expanding_poisson_loglik"} <= set(r["smoothing"])
    assert "smoothed_vs_expanding" in r["bootstrap_test"]
    assert "mu_smoothed" in nxt.columns
    json.loads((tmp_path / "forecast_results.json").read_text())


def test_gk_target_uses_suffix(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    forecast.run("gk_mainshock", n_sim=50, n_boot=50)
    assert (tmp_path / "forecast_results_gk.json").exists()
    assert (tmp_path / "models" / "lgbm_gk.txt").exists()


def test_eval_parquet_has_no_future_rows(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    forecast.run("zbz_mainshock", n_sim=50, n_boot=50)
    ev = pd.read_parquet(tmp_path / "forecast_eval.parquet")
    assert set(ev["split"]) == {"valid", "test"} and ev["y"].notna().all()
    assert ev["month"].max() <= pd.Timestamp("2026-10-01")