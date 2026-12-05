import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import (add_transforms, build_panel, grid_index, grid_shape, neighbor_sum,
                          window_sum)
from tests.synth import make_events

END = pd.Timestamp("2026-11-23 15:55:43", tz="UTC")


def _panel(ev, **kw):
    return build_panel(ev, "zbz_mainshock", 2010, END, config.TRAIN_END, config.VALID_END, **kw)


def test_grid_shape_and_index_edges():
    assert grid_shape() == (17, 46)
    iy, ix, inside = grid_index([-11.0, 6.0, 7.0], [95.0, 141.0, 100.0])
    assert iy.tolist()[:2] == [0, 16] and ix.tolist()[:2] == [0, 45]
    assert inside.tolist() == [True, True, False]


def test_window_sum_uses_only_previous_months():
    cube = np.arange(1, 21, dtype=float).reshape(20, 1, 1)
    out = window_sum(cube, 3)
    assert out[0, 0, 0] == 0
    assert out[1, 0, 0] == 1
    assert out[10, 0, 0] == cube[7:10].sum()
    assert window_sum(cube, 100)[5, 0, 0] == cube[:5].sum()


def test_neighbor_sum_excludes_self_and_handles_edges():
    a = np.zeros((1, 4, 4))
    a[0, 0, 0] = 5.0
    a[0, 1, 1] = 2.0
    out = neighbor_sum(a)
    assert out[0, 0, 0] == 2.0
    assert out[0, 1, 1] == 5.0
    assert out[0, 2, 2] == 2.0
    assert out[0, 3, 3] == 0.0


def test_panel_structure_and_splits():
    p = _panel(make_events())
    df, meta = p.df, p.meta
    assert set(df["split"]) == {"train", "valid", "test", "future"}
    assert df[df["split"] == "future"]["y"].isna().all()
    assert df[df["split"] != "future"]["y"].notna().all()
    assert meta["future_month"] == "2026-11" and meta["last_full_month"] == "2026-10"
    assert df.groupby("cell").size().nunique() == 1       # balanced panel
    assert df.loc[df.split == "train", "month"].max() <= pd.Timestamp(config.TRAIN_END)
    assert df.loc[df.split == "test", "month"].min() > pd.Timestamp(config.VALID_END)
    assert (df["exp_rate"] > 0).all() and (df["static_rate"] > 0).all()


def test_target_counts_match_catalog():
    ev = make_events(seed=1)
    p = _panel(ev)
    last_full = pd.Timestamp("2026-10-31", tz="UTC")
    sel = ev[(ev["zbz_mainshock"]) & (ev["time"] <= last_full + pd.Timedelta(days=1))]
    total_panel = p.df["y"].sum()
    iy, ix, _ = grid_index(sel["latitude"], sel["longitude"])
    act = set(p.df["cell"])
    in_act = ((iy * 46 + ix).tolist())
    expected = sum(1 for c, t in zip(in_act, sel["time"])
                   if c in act and t.year * 12 + t.month - 1 >= 2010 * 12 + 12)
    assert total_panel == expected


def test_features_are_causal():
    """Changing or removing events at/after month t must not change any feature of month t."""
    ev = make_events(seed=2)
    full = _panel(ev).df
    cut = pd.Timestamp("2020-06-01", tz="UTC")
    trunc = _panel(ev[ev["time"] < cut]).df
    cells = set(full["cell"]) & set(trunc["cell"])
    cols = ["lag1", "lag3", "lag12", "nbr_lag1", "mag_lag1"]
    cut_n = pd.Timestamp("2020-06-01")
    a = full[full["cell"].isin(cells) & (full["month"] < cut_n)].sort_values(["month", "cell"])
    b = trunc[trunc["cell"].isin(cells) & (trunc["month"] < cut_n)].sort_values(["month", "cell"])
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))
    np.testing.assert_allclose(a["exp_rate"].to_numpy(), b["exp_rate"].to_numpy(), rtol=1e-12)


def test_future_features_use_last_full_month_only():
    ev = make_events(seed=3)
    p1 = _panel(ev).df
    extra = ev.copy()
    extra.loc[extra.index[-1], "time"] = END
    p2 = _panel(extra).df
    f1 = p1[p1.split == "future"].sort_values("cell")
    f2 = p2[p2.split == "future"].sort_values("cell")
    pd.testing.assert_frame_equal(f1[["lag1", "lag3"]].reset_index(drop=True),
                                  f2[["lag1", "lag3"]].reset_index(drop=True))


def test_zone_comes_from_training_events_only():
    ev = make_events(seed=4)
    p = _panel(ev).df
    assert set(p["zone"]).issubset({0, 1, 2, 3})
    assert (p.groupby("cell")["zone"].nunique() == 1).all()


def test_split_validation_error():
    with pytest.raises(ValueError):
        build_panel(make_events(), "zbz_mainshock", 2010, END, "2010-06-30", "2021-12-31")


def test_add_transforms():
    d = add_transforms(_panel(make_events()).df)
    assert np.isfinite(d[["log_exp_rate", "log1p_lag1", "log1p_nbr_lag1"]]).all().all()
    


def test_smoothed_rate_columns_exist_and_are_positive():
    from src.features import SMOOTH_BANDWIDTHS, smooth_col
    d = _panel(make_events(seed=6)).df
    for h in SMOOTH_BANDWIDTHS:
        assert (d[smooth_col(h)] > 0).all()


def test_smoothed_rate_conserves_active_total_per_month():
    from src.features import smooth_col
    d = _panel(make_events(seed=6)).df
    g = d.groupby("t")[["exp_rate", smooth_col(2.0)]].sum()
    np.testing.assert_allclose(g["exp_rate"].to_numpy(), g[smooth_col(2.0)].to_numpy(), rtol=1e-9)


def test_tiny_bandwidth_reproduces_expanding_rate():
    from src.features import smooth_col
    d = _panel(make_events(seed=6), smooth_bandwidths=(0.05,)).df
    np.testing.assert_allclose(d["exp_rate"].to_numpy(), d[smooth_col(0.05)].to_numpy(), rtol=1e-6)


def test_smoothed_rate_is_causal():
    from src.features import smooth_col
    ev = make_events(seed=8)
    cut = pd.Timestamp("2020-06-01", tz="UTC")
    full = _panel(ev).df
    trunc = _panel(ev[ev["time"] < cut]).df
    cut_n = pd.Timestamp("2020-06-01")
    col = smooth_col(2.0)
    a = full[(full["month"] < cut_n)].sort_values(["month", "cell"])
    b = trunc[(trunc["month"] < cut_n)].sort_values(["month", "cell"])
    np.testing.assert_allclose(a[col].to_numpy(), b[col].to_numpy(), rtol=1e-9)