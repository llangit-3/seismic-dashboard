import numpy as np
import pandas as pd
import pytest

from src import catalog_stats as cs


def _gr_mags(rng, n, b=1.0, mc=4.5):
    return np.round(mc - 0.05 + rng.exponential(1.0 / (b * np.log(10)), n), 1)


def _synthetic_catalog(seed=0, n_background=1500, n_mainshocks=25):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("1995-01-01", tz="UTC")
    span_years = 20.0
    rows = []
    for _ in range(n_background):
        rows.append((rng.uniform(0, span_years), rng.uniform(-8, 2), rng.uniform(100, 110),
                     _gr_mags(rng, 1)[0]))
    for _ in range(n_mainshocks):
        t_main = rng.uniform(0, span_years - 1.5)
        lat, lon = rng.uniform(-8, 2), rng.uniform(100, 110)
        m_main = round(rng.uniform(6.0, 7.5), 1)
        rows.append((t_main, lat, lon, m_main))
        n_after = int(10 ** (0.8 * (m_main - 4.5)))
        c = 0.002
        for m in _gr_mags(rng, n_after):
            if m >= m_main:
                continue
            t_after = c * ((1 + 1.0 / c) ** rng.uniform() - 1)      # Omori, p = 1
            rows.append((t_main + t_after, lat + rng.normal(0, 0.2),
                         lon + rng.normal(0, 0.2), m))
    df = pd.DataFrame(rows, columns=["t", "latitude", "longitude", "mag"])
    df["time"] = t0 + pd.to_timedelta(df["t"] * 365.25, unit="D")
    df = df.sort_values("time").reset_index(drop=True)
    df["id"] = [f"ev{i}" for i in range(len(df))]
    df["year"] = df["time"].dt.year
    df["mag_type_group"] = "mb"
    return df.drop(columns="t")

def test_b_value_recovers_true_b():
    rng = np.random.default_rng(1)
    mags = _gr_mags(rng, 20000, b=1.0)
    res = cs.b_value_bootstrap(mags, 4.5, n_boot=300)
    assert abs(res["b"] - 1.0) < 0.05
    assert res["ci_low"] < 1.0 < res["ci_high"]
    assert res["se"] > 0


def test_b_value_too_few_events_is_nan():
    assert np.isnan(cs.b_value_mle([4.5] * 10, 4.5)["b"])


def test_mc_recovers_known_completeness():
    rng = np.random.default_rng(2)
    full = np.round(4.0 - 0.05 + rng.exponential(1.0 / np.log(10), 60000), 1)
    keep = (full >= 4.5) | (rng.uniform(size=full.size) < 0.25)   # incomplete below 4.5
    mags = full[keep]
    assert cs.mc_maxc(mags) == 4.5
    assert abs(cs.mc_gft(mags, 95.0) - 4.5) <= 0.2
    assert cs.estimate_mc(mags)["mc"] == pytest.approx(4.5, abs=0.2)


def test_fmd_table_cumulative_consistent():
    tab = cs.fmd_table([4.5, 4.5, 4.6, 4.8])
    assert tab[0] == {"mag": 4.5, "count": 2, "cumulative": 4}
    assert tab[-1]["cumulative"] == 1


def test_recommend_start_year():
    eras = pd.DataFrame({"era_start": [1990, 1995, 2000, 2005], "mc": [4.8, 4.4, 4.7, 4.4]})
    assert cs.recommend_start_year(eras, 4.5) == 2005
    eras["mc"] = [4.8, 4.4, 4.5, 4.4]
    assert cs.recommend_start_year(eras, 4.5) == 1995
    eras["mc"] = [4.4, 4.4, 4.4, 4.9]
    assert cs.recommend_start_year(eras, 4.5) is None

def test_gk_windows_match_published_table():
    d, t = cs.gk_windows(np.array([5.0, 6.0, 7.0]))
    assert d == pytest.approx([40, 54, 70], rel=0.06)       # km (Gardner & Knopoff 1974)
    assert t == pytest.approx([155, 510, 960], rel=0.1)      # days


def test_gk_declustering_removes_aftershocks_keeps_largest():
    df = _synthetic_catalog()
    keep = cs.decluster_gk(df)
    assert 0.1 < 1 - keep.mean() < 0.8
    assert keep[df["mag"].idxmax()]


def test_zbz_declustering_removes_aftershocks_keeps_largest():
    df = _synthetic_catalog()
    res = cs.decluster_zbz(df, b=1.0)
    keep = res["mainshock"]
    assert 0.1 < 1 - keep.mean() < 0.8
    assert keep[df["mag"].idxmax()]
    assert res["threshold"]["bimodal_gap"] > 1.0
    assert (res["parent"][res["log_eta"] < res["threshold"]["threshold"]] >= 0).all()


def test_zbz_parent_always_earlier():
    df = _synthetic_catalog(seed=3, n_background=400, n_mainshocks=8)
    parent, log_eta = cs.zbz_nearest_neighbor(df, b=1.0, block=64)
    has = parent >= 0
    assert (parent[has] < np.arange(len(df))[has]).all()
    assert np.isinf(log_eta[0]) and parent[0] == -1
    
def test_dispersion_test_poisson_vs_overdispersed():
    rng = np.random.default_rng(5)
    pois = cs.poisson_dispersion_test(rng.poisson(10, 300))
    over = cs.poisson_dispersion_test(rng.negative_binomial(2, 2 / 12, 300))   # mean 10
    assert 0.01 < pois["p_overdispersed"] < 0.99
    assert over["dispersion_index"] > 3
    assert over["p_overdispersed"] < 1e-6


def test_interevent_test_poisson_has_cv_near_one():
    rng = np.random.default_rng(6)
    times = np.cumsum(rng.exponential(3600.0, 3000))
    res = cs.interevent_test(times)
    assert res["cv"] == pytest.approx(1.0, abs=0.1)


def test_monthly_counts_excludes_partial_month():
    times = pd.Series(pd.to_datetime(["2020-01-15", "2020-01-20", "2020-03-02", "2020-04-10"],
                                     utc=True))
    m = cs.monthly_counts(times, 2020, pd.Timestamp("2020-04-12", tz="UTC"))
    assert m.index[0] == pd.Period("2020-01") and m.index[-1] == pd.Period("2020-03")
    assert m.tolist() == [2, 0, 1]

def test_declustering_reduces_overdispersion_end_to_end():
    df = _synthetic_catalog()
    stats, an = cs.analyze(df)
    raw = stats["tests"]["raw"]["dispersion"]["dispersion_index"]
    gk = stats["tests"]["gk"]["dispersion"]["dispersion_index"]
    zbz = stats["tests"]["zbz"]["dispersion"]["dispersion_index"]
    assert raw > gk and raw > zbz
    assert abs(stats["b_value"]["raw"]["b"] - 1.0) < 0.15
    assert {"gk_mainshock", "zbz_mainshock", "zbz_cluster"} <= set(an.columns)
    assert stats["analysis"]["mc_used"] == 4.5
    
def test_config_start_year_override(monkeypatch):
    from src import config
    df = _synthetic_catalog()
    monkeypatch.setattr(config, "ANALYSIS_START_YEAR", 2000)
    stats, an = cs.analyze(df)
    assert stats["analysis"]["start_year"] == 2000
    assert stats["analysis"]["recommended_start_year"] == 1995
    assert an["year"].min() >= 2000
    assert len(stats["b_vs_mc"]) > 5
    assert all(r["group"].startswith(("mb@", "all@")) for r in stats["b_value"]["by_type"])